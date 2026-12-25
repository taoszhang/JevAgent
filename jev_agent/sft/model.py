"""Decision SFT model construction, frozen BF16 visual replication, and FSDP wrapping."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from safetensors.torch import load_file
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5Model,
    Qwen3_5VisionModel,
)

from ..inference.decision_io import MAX_OPTIONS
from ..inference.modeling_jev import enable_noncausal_full_attention
from .dataset import build_default_codes
from .kernels import install_training_convolution


def resolve_checkpoint_dir(name_or_path: str | Path) -> Path:
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=str(name_or_path),
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.txt",
                "model-*.safetensors",
                "model.safetensors",
                "readout.safetensors",
            ],
        )
    )


class DecisionSFTModel(torch.nn.Module):
    """Qwen3.5 multimodal backbone + 255-way linear decision readout for SFT."""

    def __init__(
        self,
        backbone: Qwen3_5Model,
        readout: torch.nn.Linear,
        *,
        freeze_vision: bool = True,
        visual_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.readout = readout
        self.freeze_vision = freeze_vision
        self.visual_dtype = visual_dtype

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        counts: torch.Tensor,
        any_image: bool = False,
    ) -> torch.Tensor:
        hook = None
        if any_image and "pixel_values" not in inputs and not self.freeze_vision:
            # Keep vision FSDP collective ordering aligned when some ranks get text-only microbatches.
            device = inputs["input_ids"].device
            vc = self.backbone.config.vision_config
            m = int(vc.spatial_merge_size)
            patch_dim = int(vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size)
            dummy_pixels = torch.zeros(m * m, patch_dim, device=device, dtype=self.visual_dtype)
            dummy_grid = torch.tensor([[1, m, m]], device=device, dtype=torch.long)
            dummy_out = self.backbone.visual(dummy_pixels, grid_thw=dummy_grid)
            pooled_dummy = getattr(dummy_out, "pooler_output", dummy_out)
            extra = pooled_dummy.sum() * 0.0
            hook = self.backbone.get_input_embeddings().register_forward_hook(
                lambda mod, args, out: out + extra.to(out.dtype)
            )
        try:
            hidden = self.backbone(**inputs, use_cache=False).last_hidden_state
        finally:
            if hook is not None:
                hook.remove()

        padding = inputs.get("attention_mask")
        if padding is None:
            last_hidden = hidden[:, -1]
        else:
            mask = padding.bool()
            idx = torch.arange(hidden.shape[1], device=hidden.device).expand_as(mask)
            last_pos = idx.masked_fill(~mask, -1).max(dim=1).values
            last_hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_pos]

        logits = self.readout(last_hidden.to(self.readout.weight.dtype)).float()
        option_idx = torch.arange(MAX_OPTIONS, device=logits.device).unsqueeze(0)
        return logits.masked_fill(option_idx >= counts.unsqueeze(1), -1e9)


def _freeze_and_sync_visual(
    visual: torch.nn.Module,
    device: torch.device,
    visual_dtype: torch.dtype,
    *,
    is_distributed: bool,
    rank: int,
) -> int:
    """Materialize frozen visual tower + merger replicas and broadcast from rank 0."""
    with torch.no_grad():
        for module in visual.modules():
            for name, param in list(module.named_parameters(recurse=False)):
                if param.is_meta:
                    if rank == 0:
                        raise RuntimeError("Rank 0 must hold materialized visual parameters.")
                    val = torch.empty(param.shape, dtype=visual_dtype, device=device)
                else:
                    val = param.detach().to(device=device, dtype=visual_dtype)
                module._parameters[name] = torch.nn.Parameter(val, requires_grad=False)
            for name, buf in list(module.named_buffers(recurse=False)):
                if buf.is_meta:
                    raise RuntimeError(f"Cannot reconstruct meta visual buffer: {name}")
                module._buffers[name] = buf.to(device=device)
        if is_distributed:
            for tensor in (*visual.parameters(), *visual.buffers()):
                dist.broadcast(tensor, src=0)
    return sum(p.numel() for p in visual.parameters())


def _load_rank0_weights(
    init_dir: Path,
    config: Any,
    processor: Any,
) -> tuple[Qwen3_5Model, torch.nn.Linear, dict[str, Any]]:
    dc_path = init_dir / "decision_config.json"
    readout_path = init_dir / "readout.safetensors"

    if dc_path.is_file() != readout_path.is_file():
        raise ValueError("Incomplete decision checkpoint. Both decision config and readout weights are required.")
    if dc_path.is_file() and readout_path.is_file():
        dc = json.loads(dc_path.read_text(encoding="utf-8"))
        codes = list(dc["codes"])
        token_ids = [int(t) for t in dc["token_ids"]]
        if len(codes) != MAX_OPTIONS or len(token_ids) != MAX_OPTIONS:
            raise ValueError("Init checkpoint decision_config.json must define 255 codes and token_ids.")
        backbone = Qwen3_5Model.from_pretrained(
            init_dir,
            config=config,
            dtype=torch.float32,
            attn_implementation="sdpa",
            use_safetensors=True,
            local_files_only=True,
        )
        weight = load_file(str(readout_path))["weight"]
        if tuple(weight.shape) != (MAX_OPTIONS, config.text_config.hidden_size):
            raise ValueError(f"Unexpected readout weight shape: {tuple(weight.shape)}")
        readout = torch.nn.Linear(config.text_config.hidden_size, MAX_OPTIONS, bias=False, dtype=torch.float32)
        with torch.no_grad():
            readout.weight.copy_(weight.to(torch.float32))
        return backbone, readout, dc

    # Fallback: initialize from a base Qwen3.5 VLM checkpoint (extracting lm_head[token_ids]).
    codes, token_ids = build_default_codes(processor.tokenizer, count=MAX_OPTIONS)
    vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
        init_dir,
        config=config,
        dtype=torch.float32,
        attn_implementation="sdpa",
        use_safetensors=True,
        local_files_only=True,
    )
    readout = torch.nn.Linear(config.text_config.hidden_size, MAX_OPTIONS, bias=False, dtype=torch.float32)
    with torch.no_grad():
        readout.weight.copy_(vlm.lm_head.weight[token_ids].to(torch.float32))
    backbone = vlm.model
    del vlm
    dc = {
        "format_version": 1,
        "base_model": str(init_dir.name),
        "codes": codes,
        "token_ids": token_ids,
        "temperature": 1.0,
        "attention_mode": "noncausal_full_attention",
        "pooling": "last",
        "prompt_format": "autojev",
    }
    return backbone, readout, dc


def build_sft_model(
    init_model: str | Path,
    *,
    device: torch.device,
    freeze_vision: bool = True,
    gradient_checkpointing: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
    fsdp_shard_size: int = 0,
    conv_backend: str | None = None,
) -> tuple[torch.nn.Module, Any, dict[str, Any], dict[str, Any]]:
    """Load and optionally FSDP-wrap ``DecisionSFTModel`` across arbitrary ranks."""
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1

    # Resolve checkpoints per node so both shared caches and node-local caches work without
    # broadcasting node-0 filesystem paths or racing concurrent downloads on the same host.
    if is_dist:
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if rank == 0:
            init_dir = resolve_checkpoint_dir(init_model)
        dist.barrier()
        if rank != 0 and local_rank == 0:
            init_dir = resolve_checkpoint_dir(init_model)
        dist.barrier()
        if local_rank != 0:
            init_dir = resolve_checkpoint_dir(init_model)
        dist.barrier()
    else:
        init_dir = resolve_checkpoint_dir(init_model)

    kernel_info = install_training_convolution(device.type, backend=conv_backend)
    config = AutoConfig.from_pretrained(init_dir, local_files_only=True, trust_remote_code=False)
    config._attn_implementation = "sdpa"
    processor = AutoProcessor.from_pretrained(init_dir, local_files_only=True, trust_remote_code=False)
    processor.tokenizer.padding_side = "left"

    if rank == 0:
        backbone, readout, decision_cfg = _load_rank0_weights(init_dir, config, processor)
        model = DecisionSFTModel(backbone, readout, freeze_vision=freeze_vision, visual_dtype=compute_dtype)
    elif device.type == "cpu":
        cpu_backbone = Qwen3_5Model(config)
        cpu_readout = torch.nn.Linear(config.text_config.hidden_size, MAX_OPTIONS, bias=False, dtype=torch.float32)
        model = DecisionSFTModel(
            cpu_backbone,
            cpu_readout,
            freeze_vision=freeze_vision,
            visual_dtype=compute_dtype,
        )
        decision_cfg = {}
    else:
        with init_empty_weights(include_buffers=False):
            empty_backbone = Qwen3_5Model(config)
            empty_readout = torch.nn.Linear(config.text_config.hidden_size, MAX_OPTIONS, bias=False)
            model = DecisionSFTModel(
                empty_backbone,
                empty_readout,
                freeze_vision=freeze_vision,
                visual_dtype=compute_dtype,
            )
        decision_cfg = {}

    if is_dist:
        cfg_holder = [decision_cfg if rank == 0 else None]
        dist.broadcast_object_list(cfg_holder, src=0)
        decision_cfg = dict(cfg_holder[0])

    model.requires_grad_(True)
    frozen_params = 0
    if freeze_vision:
        frozen_params = _freeze_and_sync_visual(
            model.backbone.visual,
            device=device,
            visual_dtype=compute_dtype,
            is_distributed=is_dist,
            rank=rank,
        )

    enable_noncausal_full_attention(model.backbone.language_model)
    if gradient_checkpointing:
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if not is_dist:
        model.backbone.language_model.to(device=device, dtype=torch.float32)
        if not freeze_vision:
            model.backbone.visual.to(device=device, dtype=torch.float32)
        model.readout.to(device=device, dtype=torch.float32)
        info = {
            "init_dir": str(init_dir),
            "world_size": 1,
            "fsdp": False,
            "freeze_vision": freeze_vision,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": frozen_params,
            "kernels": kernel_info,
        }
        return model, processor, decision_cfg, info

    if device.type == "cpu":
        # PyTorch FSDP requires a non-CPU accelerator; use DDP on CPU for multi-rank CI/smoke testing.
        model.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            for tensor in (*model.parameters(), *model.buffers()):
                dist.broadcast(tensor, src=0)
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        info = {
            "init_dir": str(init_dir),
            "world_size": world_size,
            "fsdp": False,
            "ddp_cpu_fallback": True,
            "freeze_vision": freeze_vision,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": frozen_params,
            "kernels": kernel_info,
        }
        return ddp_model, processor, decision_cfg, info

    def _materialize_meta(module: torch.nn.Module) -> None:
        for name, p in list(module.named_parameters(recurse=False)):
            if p.is_meta:
                setattr(
                    module,
                    name,
                    torch.nn.Parameter(
                        torch.empty(p.shape, device=device, dtype=torch.float32),
                        requires_grad=p.requires_grad,
                    ),
                )
        for name, b in list(module.named_buffers(recurse=False)):
            if b.is_meta:
                raise RuntimeError(f"Cannot reconstruct meta buffer: {name}")
            module._buffers[name] = b.to(device)

    process_group = None
    strategy = ShardingStrategy.FULL_SHARD
    effective_shard = world_size if (fsdp_shard_size <= 0 or fsdp_shard_size >= world_size) else int(fsdp_shard_size)
    if effective_shard < world_size:
        if world_size % effective_shard != 0:
            raise ValueError(f"world_size ({world_size}) must be divisible by fsdp_shard_size ({effective_shard}).")
        backend_name = "nccl" if device.type == "cuda" else "gloo"
        shard_pg = replica_pg = None
        for s in range(0, world_size, effective_shard):
            ranks = list(range(s, s + effective_shard))
            g = dist.new_group(ranks, backend=backend_name)
            if rank in ranks:
                shard_pg = g
        for local_idx in range(effective_shard):
            ranks = list(range(local_idx, world_size, effective_shard))
            g = dist.new_group(ranks, backend=backend_name)
            if rank in ranks:
                replica_pg = g
        process_group = (shard_pg, replica_pg)
        strategy = ShardingStrategy.HYBRID_SHARD

    wrap_classes = {Qwen3_5DecoderLayer} if freeze_vision else {Qwen3_5DecoderLayer, Qwen3_5VisionModel}
    ignored = [model.backbone.visual] if freeze_vision else []
    fsdp_device_id = device if device.type == "cuda" else None

    wrapped = FSDP(
        model,
        auto_wrap_policy=ModuleWrapPolicy(wrap_classes),
        ignored_modules=ignored,
        device_id=fsdp_device_id,
        param_init_fn=_materialize_meta,
        sync_module_states=True,
        use_orig_params=True,
        process_group=process_group,
        sharding_strategy=strategy,
        limit_all_gathers=True,
        mixed_precision=MixedPrecision(
            param_dtype=compute_dtype,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        ),
    )

    info = {
        "init_dir": str(init_dir),
        "world_size": world_size,
        "fsdp": True,
        "sharding_strategy": strategy.name,
        "fsdp_shard_size": effective_shard,
        "freeze_vision": freeze_vision,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "kernels": kernel_info,
    }
    return wrapped, processor, decision_cfg, info
