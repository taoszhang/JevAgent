"""Export a trained FSDP or single-process ``DecisionSFTModel`` to a standalone Hugging Face directory."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, StateDictType

_TOKENIZER_ASSET_NAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)


def gather_full_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Gather all model parameters to CPU on rank 0 (empty dict on non-zero ranks)."""
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0

    if isinstance(model, FSDP):
        cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
            raw_state = model.state_dict()
        base_mod = model.module
    elif isinstance(model, torch.nn.parallel.DistributedDataParallel):
        base_mod = model.module
        raw_state = {k: v.detach().cpu() for k, v in base_mod.state_dict().items()} if rank == 0 else {}
    else:
        raw_state = {k: v.detach().cpu() for k, v in model.state_dict().items()} if rank == 0 else {}
        base_mod = model

    if rank != 0:
        return {}

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        norm_key = k.replace("_fsdp_wrapped_module.", "")
        cleaned[norm_key] = v.detach().cpu()

    # Ensure frozen/ignored visual parameters and buffers are always included on rank 0.
    for name, p in base_mod.named_parameters():
        norm_key = name.replace("_fsdp_wrapped_module.", "")
        if norm_key not in cleaned:
            cleaned[norm_key] = p.detach().cpu()

    return cleaned


def export_hf_checkpoint(
    model: torch.nn.Module,
    *,
    template_dir: Path,
    output_dir: Path,
    decision_config: Mapping[str, Any],
    max_length: int,
    image_min_pixels: int = 65536,
    image_max_pixels: int = 1638400,
    temperature: float = 1.0,
    backbone_dtype: torch.dtype = torch.bfloat16,
    readout_dtype_name: str = "bfloat16",
    max_shard_bytes: int = 4_800_000_000,
    step: int | None = None,
) -> Path | None:
    """Export model weights, tokenizer/processor assets, and standalone AutoModel code.

    Must be called collectively by all ranks when ``model`` is FSDP-wrapped; only
    rank 0 writes files to ``output_dir``.
    """
    if readout_dtype_name not in ("bfloat16", "float32"):
        raise ValueError("readout_dtype_name must be 'bfloat16' or 'float32'.")
    readout_torch_dtype = getattr(torch, readout_dtype_name)

    state = gather_full_state_dict(model)
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    if rank != 0:
        if is_dist:
            dist.barrier()
        return None

    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError("Choose a new checkpoint destination.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(dir=output_dir.parent, prefix=f".{output_dir.name}."))

    if "readout.weight" not in state:
        raise KeyError("Missing 'readout.weight' in gathered model state_dict.")

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(max(prev_threads, min(16, os.cpu_count() or 1)))
    try:
        readout_weight = state.pop("readout.weight").to(readout_torch_dtype).contiguous()
        if not torch.isfinite(readout_weight).all():
            raise RuntimeError("Nonfinite values detected in readout.weight during export.")
        save_file({"weight": readout_weight}, str(stage_dir / "readout.safetensors"))

        backbone_tensors: list[tuple[str, torch.Tensor]] = []
        for k in sorted(list(state.keys())):
            raw_tensor = state.pop(k)
            if not k.startswith("backbone."):
                continue
            sub_key = k.removeprefix("backbone.")
            # Skip non-persistent rotary inv_freq buffers if present; Qwen3_5Model reconstructs them.
            if sub_key.endswith(".rotary_emb.inv_freq"):
                continue
            tensor = raw_tensor.to(backbone_dtype).contiguous()
            del raw_tensor
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Nonfinite values detected in {sub_key} during export.")
            backbone_tensors.append((sub_key, tensor))
        state.clear()

        shards: list[dict[str, torch.Tensor]] = []
        current_shard: dict[str, torch.Tensor] = {}
        current_bytes = 0
        total_bytes = 0

        for key, tensor in backbone_tensors:
            nbytes = tensor.numel() * tensor.element_size()
            if current_shard and current_bytes + nbytes > max_shard_bytes:
                shards.append(current_shard)
                current_shard = {}
                current_bytes = 0
            current_shard[key] = tensor
            current_bytes += nbytes
            total_bytes += nbytes
        if current_shard:
            shards.append(current_shard)
        backbone_tensors.clear()

        weight_map: dict[str, str] = {}
        num_shards = len(shards)
        for idx, shard_dict in enumerate(shards, 1):
            fname = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            save_file(shard_dict, str(stage_dir / fname), metadata={"format": "pt"})
            for k in shard_dict:
                weight_map[k] = fname
            shard_dict.clear()
    finally:
        torch.set_num_threads(prev_threads)

    (stage_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Write config.json with AutoModel remote-code mapping.
    cfg = json.loads((Path(template_dir) / "config.json").read_text(encoding="utf-8"))
    for key in ("_name_or_path", "name_or_path", "_commit_hash"):
        cfg.pop(key, None)
    cfg["architectures"] = ["JevDecisionModel"]
    cfg["auto_map"] = {"AutoModel": "modeling_jev.JevDecisionModel"}
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"]["dtype"] = "bfloat16" if backbone_dtype == torch.bfloat16 else "float32"
    (stage_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Write decision_config.json.
    dc_out = {
        "format_version": 1,
        "codes": list(decision_config["codes"]),
        "token_ids": [int(t) for t in decision_config["token_ids"]],
        "temperature": float(temperature),
        "attention_mode": "noncausal_full_attention",
        "pooling": str(decision_config.get("pooling", "last")),
        "prompt_format": "autojev",
        "max_length": int(max_length),
        "readout_dtype": readout_dtype_name,
        "image_min_pixels": int(image_min_pixels),
        "image_max_pixels": int(image_max_pixels),
    }
    if step is not None:
        dc_out["trained_steps"] = int(step)
    (stage_dir / "decision_config.json").write_text(json.dumps(dc_out, indent=2) + "\n", encoding="utf-8")

    # Copy tokenizer, processor, and chat_template assets.
    template_dir = Path(template_dir)
    for asset_name in _TOKENIZER_ASSET_NAMES:
        src = template_dir / asset_name
        if src.is_file():
            shutil.copyfile(src, stage_dir / asset_name)

    # Embed standalone AutoModel inference modules (decision_io.py + modeling_jev.py + requirements.txt).
    infer_dir = Path(__file__).resolve().parent.parent / "inference"
    shutil.copyfile(infer_dir / "decision_io.py", stage_dir / "decision_io.py")
    shutil.copyfile(infer_dir / "modeling_jev.py", stage_dir / "modeling_jev.py")
    (stage_dir / "requirements.txt").write_text(
        "torch>=2.6.0\ntorchvision>=0.21.0\ntransformers>=5.16.0\naccelerate>=1.2.0\nsafetensors>=0.4.5\nhuggingface_hub>=0.27.0\nPillow>=10.0.0\n",
        encoding="utf-8",
    )

    stage_dir.rename(output_dir)

    if is_dist:
        dist.barrier()
    return output_dir
