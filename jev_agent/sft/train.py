"""Distributed FSDP Supervised Fine-Tuning (SFT) entry point for JevAgent.

Trains a JevAgent decision model directly on ``JevAgent-SFT``
(``balrog`` or ``mobile_gui`` subset) and exports standalone Hugging Face
checkpoints compatible with ``AutoModel.from_pretrained(..., trust_remote_code=True)``.

Example (8 GPUs):
    torchrun --nproc_per_node=8 -m jev_agent.sft.train \\
        --config configs/sft_balrog_27b.json \\
        --data-dir ./JevAgent-SFT/balrog \\
        --output-dir ./outputs/jevagent-balrog-sft
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from .dataset import (
    BatchCollator,
    SFTDataset,
    balanced_shards,
    build_epoch_plan,
    plan_microbatches,
)
from .export import export_hf_checkpoint
from .losses import categorical_losses
from .model import build_sft_model


def _clip_grad_norm(model: torch.nn.Module, max_norm: float = 1.0) -> float:
    if isinstance(model, FSDP):
        norm = model.clip_grad_norm_(max_norm)
    else:
        params = [p for p in model.parameters() if p.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
    return float(norm.item() if isinstance(norm, torch.Tensor) else norm)


def _cosine_lr_factor(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step <= warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))


def _load_merged_args(cli_args: argparse.Namespace) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "init_model": "taoszhang/JevAgent-Base-27B",
        "epochs": 1,
        "max_steps": 0,
        "global_batch_size": 512,
        "micro_batch_size": 8,
        "token_budget": 16384,
        "max_input_length": 16384,
        "length_window": 8192,
        "pad_multiple": 128,
        "lr": 2e-6,
        "weight_decay": 0.01,
        "warmup_ratio": 0.15,
        "max_grad_norm": 1.0,
        "seed": 20260920,
        "freeze_vision": True,
        "gradient_checkpointing": True,
        "fsdp_shard_size": 0,
        "compute_dtype": "bfloat16",
        "readout_export_dtype": "bfloat16",
        "backbone_export_dtype": "bfloat16",
        "image_min_pixels": 65536,
        "image_max_pixels": 1638400,
        "source_weights": {},
        "save_every": 200,
        "export_final": True,
        "wandb": "disabled",
        "wandb_project": "JevAgent-SFT",
        "conv_backend": "auto",
    }
    if cli_args.config is not None:
        from_file = json.loads(Path(cli_args.config).read_text(encoding="utf-8"))
        unknown = set(from_file) - defaults.keys() - {"device", "max_samples", "image_root", "data_dir", "output_dir"}
        if unknown:
            raise ValueError(f"Unknown training options: {sorted(unknown)}")
        defaults.update(from_file)

    overrides = {
        k: v
        for k, v in vars(cli_args).items()
        if k != "config" and v is not None
    }
    defaults.update(overrides)
    return defaults


def run_training(cfg: dict[str, Any]) -> Path | None:
    for key in ("epochs", "global_batch_size", "micro_batch_size", "token_budget", "max_input_length",
                "length_window", "pad_multiple"):
        if int(cfg[key]) <= 0:
            raise ValueError(f"{key} must be positive.")
    if int(cfg.get("max_steps") or 0) < 0:
        raise ValueError("max_steps cannot be negative.")
    has_dist_env = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if has_dist_env and not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available() and cfg.get("device") != "cpu":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
        owns_pg = True
    else:
        owns_pg = False
        if dist.is_available() and dist.is_initialized():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            device = torch.device("cuda", local_rank) if (torch.cuda.is_available() and cfg.get("device") != "cpu") else torch.device("cpu")
        else:
            device = torch.device("cuda", 0) if (torch.cuda.is_available() and cfg.get("device") != "cpu") else torch.device("cpu")

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1

    try:
        torch.manual_seed(int(cfg["seed"]))
        compute_dtype = getattr(torch, str(cfg["compute_dtype"]))
        if device.type == "cpu" and compute_dtype == torch.float16:
            compute_dtype = torch.float32

        out_dir = Path(cfg["output_dir"])
        if out_dir.is_symlink() or (out_dir.exists() and any(out_dir.iterdir())):
            raise FileExistsError("Use an empty output directory for each training run.")
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)

        model, processor, decision_cfg, model_info = build_sft_model(
            cfg["init_model"],
            device=device,
            freeze_vision=bool(cfg["freeze_vision"]),
            gradient_checkpointing=bool(cfg["gradient_checkpointing"]),
            compute_dtype=compute_dtype,
            fsdp_shard_size=int(cfg["fsdp_shard_size"]),
            conv_backend=str(cfg["conv_backend"]),
        )
        template_dir = Path(model_info["init_dir"])

        dataset = SFTDataset(
            Path(cfg["data_dir"]),
            image_root=Path(cfg["image_root"]) if cfg.get("image_root") else None,
            source_weights=cfg.get("source_weights") or {},
            max_samples=cfg.get("max_samples"),
        )
        plan = build_epoch_plan(
            dataset.entries,
            epochs=int(cfg["epochs"]),
            global_batch_size=int(cfg["global_batch_size"]),
            seed=int(cfg["seed"]),
            length_window=int(cfg["length_window"]),
        )
        total_schedule_steps = len(plan)
        stop_step = min(total_schedule_steps, int(cfg["max_steps"])) if int(cfg.get("max_steps") or 0) > 0 else total_schedule_steps
        warmup_steps = max(1, int(total_schedule_steps * float(cfg["warmup_ratio"])))

        collator = BatchCollator(
            processor=processor,
            codes=decision_cfg["codes"],
            image_root=dataset.image_root,
            image_min_pixels=int(cfg["image_min_pixels"]),
            image_max_pixels=int(cfg["image_max_pixels"]),
            max_input_length=int(cfg["max_input_length"]),
            pad_multiple=int(cfg["pad_multiple"]),
            pixel_dtype=compute_dtype,
        )

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        use_foreach = device.type == "cuda"
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
            foreach=use_foreach,
        )

        wandb_run = None
        if rank == 0:
            run_meta = {
                "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()},
                "dataset": {
                    "jsonl": str(dataset.jsonl_path),
                    "unique_rows": dataset.unique_rows,
                    "effective_epoch_rows": len(dataset),
                    "total_schedule_steps": total_schedule_steps,
                    "stop_step": stop_step,
                },
                "model": model_info,
            }
            (out_dir / "training_config.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"event": "sft_start", **run_meta["dataset"], "world_size": world_size}), flush=True)
            if cfg.get("wandb") in ("online", "offline"):
                import wandb

                wandb_run = wandb.init(
                    project=str(cfg.get("wandb_project", "JevAgent-SFT")),
                    name=out_dir.name,
                    dir=str(out_dir),
                    mode=str(cfg["wandb"]),
                    config={"dataset": {k: v for k, v in run_meta["dataset"].items() if k != "jsonl"}},
                )

        model.train()
        save_every = int(cfg.get("save_every") or 0)

        for step_idx in range(stop_step):
            t0 = time.monotonic()
            step_meta = plan[step_idx]
            shards = balanced_shards(step_meta["entries"], world_size)
            local_entries = shards[rank]

            # If global_batch_size < world_size on final partial batch, keep a filler entry with 0 loss weight.
            encoded_rows = [collator.encode_row(dataset.read_record(e)) for e in local_entries]
            if encoded_rows:
                micro_list = plan_microbatches(
                    encoded_rows,
                    token_budget=int(cfg["token_budget"]),
                    micro_batch_size=int(cfg["micro_batch_size"]),
                    max_input_length=int(cfg["max_input_length"]),
                    pad_multiple=int(cfg["pad_multiple"]),
                )
                filler_row = min(encoded_rows, key=lambda r: len(r["input_ids"]))
            else:
                micro_list = []
                filler_row = collator.encode_row(dataset.read_record(step_meta["entries"][0]))

            local_rounds = len(micro_list)
            if is_dist:
                rounds_tensor = torch.tensor(local_rounds, device=device, dtype=torch.long)
                dist.all_reduce(rounds_tensor, op=dist.ReduceOp.MAX)
                total_rounds = int(rounds_tensor.item())
            else:
                total_rounds = max(1, local_rounds)

            optimizer.zero_grad(set_to_none=True)
            totals = torch.zeros(3, device=device, dtype=torch.float32)
            global_count = int(step_meta["global_count"])

            for r_idx in range(total_rounds):
                real_rows = micro_list[r_idx] if r_idx < len(micro_list) else []
                count = len(real_rows)
                inputs, target, counts, raw_tokens = collator.collate(real_rows if count > 0 else [filler_row])
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                target = target.to(device, non_blocking=True)
                counts = counts.to(device, non_blocking=True)

                logits = model(inputs, counts, any_image=bool(step_meta["any_image"]))
                logp = logits.log_softmax(dim=-1)
                loss, brier = categorical_losses(logp, target)

                # Scale by (count * world_size / global_count) so FSDP's 1/world_size grad average equals exact global mean.
                scaled_loss = loss * (count * world_size / global_count)
                scaled_loss.backward()
                if count > 0:
                    totals += torch.stack(
                        (
                            loss.detach() * count,
                            brier.detach() * count,
                            torch.tensor(float(raw_tokens), device=device, dtype=torch.float32),
                        )
                    )

            grad_norm = _clip_grad_norm(model, float(cfg["max_grad_norm"]))
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Nonfinite gradient norm at step {step_idx + 1}: {grad_norm}")

            step_num = step_idx + 1
            lr_factor = _cosine_lr_factor(step_num, total_schedule_steps, warmup_steps)
            current_lr = float(cfg["lr"]) * lr_factor
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            if is_dist:
                dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            elapsed = max(1e-6, time.monotonic() - t0)

            if rank == 0:
                loss_val, brier_val, tok_val = totals.tolist()
                metrics = {
                    "step": step_num,
                    "epoch": step_meta["epoch"],
                    "loss": round(loss_val / global_count, 6),
                    "brier": round(brier_val / global_count, 6),
                    "grad_norm": round(grad_norm, 6),
                    "lr": current_lr,
                    "tokens": int(tok_val),
                    "tokens_per_sec": round(tok_val / elapsed, 1),
                    "seconds": round(elapsed, 3),
                }
                if device.type == "cuda":
                    metrics["allocated_gb"] = round(torch.cuda.memory_allocated(device) / 1e9, 2)
                    metrics["max_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
                print(json.dumps(metrics), flush=True)
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(metrics) + "\n")
                if wandb_run is not None:
                    wandb_run.log(metrics, step=step_num)

            if save_every > 0 and step_num % save_every == 0 and step_num < stop_step:
                ckpt_export_dir = out_dir / "exports" / f"step_{step_num:06d}"
                export_hf_checkpoint(
                    model,
                    template_dir=template_dir,
                    output_dir=ckpt_export_dir,
                    decision_config=decision_cfg,
                    max_length=int(cfg["max_input_length"]),
                    image_min_pixels=int(cfg["image_min_pixels"]),
                    image_max_pixels=int(cfg["image_max_pixels"]),
                    backbone_dtype=getattr(torch, str(cfg["backbone_export_dtype"])),
                    readout_dtype_name=str(cfg["readout_export_dtype"]),
                    step=step_num,
                )

        exported_path: Path | None = None
        if cfg.get("export_final", True):
            final_dir = out_dir / "exported_model"
            exported_path = export_hf_checkpoint(
                model,
                template_dir=template_dir,
                output_dir=final_dir,
                decision_config=decision_cfg,
                max_length=int(cfg["max_input_length"]),
                image_min_pixels=int(cfg["image_min_pixels"]),
                image_max_pixels=int(cfg["image_max_pixels"]),
                backbone_dtype=getattr(torch, str(cfg["backbone_export_dtype"])),
                readout_dtype_name=str(cfg["readout_export_dtype"]),
                step=stop_step,
            )
            if rank == 0:
                print(json.dumps({"event": "sft_export_complete", "step": stop_step, "exported_model": str(final_dir)}), flush=True)

        if wandb_run is not None:
            wandb_run.finish()
        return exported_path
    finally:
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FSDP Supervised Fine-Tuning (SFT) for JevAgent decision models.")
    p.add_argument("--config", type=Path, help="JSON training recipe file (e.g. configs/sft_balrog_27b.json)")
    p.add_argument("--init-model", dest="init_model", help="Base checkpoint path or HF repo ID (default: taoszhang/JevAgent-Base-27B)")
    p.add_argument("--data-dir", dest="data_dir", type=Path, required=True, help="JevAgent-SFT subset directory containing train.jsonl and images/")
    p.add_argument("--image-root", dest="image_root", type=Path, help="Optional override directory for resolving relative image paths")
    p.add_argument("--output-dir", dest="output_dir", type=Path, required=True, help="Output directory for logs and exported Hugging Face checkpoints")
    p.add_argument("--epochs", type=int)
    p.add_argument("--max-steps", dest="max_steps", type=int, help="Optional step cap (0 runs full epoch schedule)")
    p.add_argument("--max-samples", dest="max_samples", type=int, help="Optional dataset sample cap for debugging/smoke tests")
    p.add_argument("--global-batch-size", dest="global_batch_size", type=int)
    p.add_argument("--micro-batch-size", dest="micro_batch_size", type=int)
    p.add_argument("--token-budget", dest="token_budget", type=int)
    p.add_argument("--max-input-length", dest="max_input_length", type=int)
    p.add_argument("--length-window", dest="length_window", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", dest="weight_decay", type=float)
    p.add_argument("--warmup-ratio", dest="warmup_ratio", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--fsdp-shard-size", dest="fsdp_shard_size", type=int, help="FSDP shard group size (0 = FULL_SHARD across all GPUs)")
    p.add_argument("--save-every", dest="save_every", type=int, help="Export intermediate HF checkpoint every N steps (0 disables)")
    p.add_argument("--readout-export-dtype", dest="readout_export_dtype", choices=("bfloat16", "float32"))
    p.add_argument("--wandb", choices=("disabled", "offline", "online"))
    p.add_argument("--conv-backend", dest="conv_backend", choices=("auto", "fla", "reference"))
    return p


def main() -> None:
    parser = build_arg_parser()
    cli_args = parser.parse_args()
    cfg = _load_merged_args(cli_args)
    run_training(cfg)


if __name__ == "__main__":
    main()
