"""End-to-end test for JevAgent SFT dataset loading, training loop, HF export, and AutoModel reload."""

from __future__ import annotations

import json

import torch
from PIL import Image
from transformers import AutoModel

from jev_agent.sft.dataset import SFTDataset, build_epoch_plan
from jev_agent.sft.train import run_training
from .test_decision_io_and_model import build_tiny_jev_checkpoint


def test_sft_dataset_upsampling_and_training_export_roundtrip(tmp_path):
    init_ckpt = build_tiny_jev_checkpoint(tmp_path / "base_jev", readout_dtype="bfloat16")

    data_dir = tmp_path / "sft_subset"
    img_dir = data_dir / "images" / "aa"
    img_dir.mkdir(parents=True)
    img_rel = "images/aa/sample.png"
    Image.new("RGB", (80, 80), color=(90, 140, 210)).save(data_dir / img_rel)

    rows = [
        {
            "id": f"{i:08d}",
            "source": "android_world" if i % 3 == 0 else "android_control/high",
            "state": "State text for training sample.",
            "images": [img_rel] if i % 2 == 0 else [],
            "question": {
                "type": "choice",
                "instructions": "Choose the matching option.",
                "options": ["Click", "Scroll", "Wait"],
                "option_keys": ["1", "2", "3"],
            },
            "target": [0, 1, 0],
        }
        for i in range(6)
    ]
    with (data_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # 2 rows have source == 'android_world'; with weight=2, effective epoch rows = 6 + 2 = 8.
    ds = SFTDataset(data_dir, source_weights={"android_world": 2})
    assert ds.unique_rows == 6
    assert len(ds) == 8
    plan = build_epoch_plan(ds.entries, epochs=2, global_batch_size=4, seed=20260920, length_window=8)
    assert len(plan) == 4

    out_dir = tmp_path / "sft_run_out"
    exported = run_training(
        {
            "init_model": str(init_ckpt),
            "data_dir": str(data_dir),
            "output_dir": str(out_dir),
            "device": "cpu",
            "epochs": 2,
            "max_steps": 4,
            "global_batch_size": 4,
            "micro_batch_size": 2,
            "token_budget": 2048,
            "max_input_length": 2048,
            "length_window": 8,
            "pad_multiple": 8,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "warmup_ratio": 0.25,
            "max_grad_norm": 1.0,
            "seed": 20260920,
            "freeze_vision": True,
            "gradient_checkpointing": False,
            "fsdp_shard_size": 0,
            "compute_dtype": "float32",
            "backbone_export_dtype": "bfloat16",
            "readout_export_dtype": "float32",
            "image_min_pixels": 64 * 64,
            "image_max_pixels": 128 * 128,
            "source_weights": {"android_world": 2},
            "save_every": 0,
            "export_final": True,
            "wandb": "disabled",
            "conv_backend": "reference",
        }
    )

    assert exported is not None and exported.is_dir()
    metrics = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 4
    assert metrics[-1]["loss"] < metrics[0]["loss"]

    # Reload exported checkpoint strictly via Hugging Face AutoModel(trust_remote_code=True)
    reloaded = AutoModel.from_pretrained(
        exported,
        trust_remote_code=True,
        device_map={"": "cpu"},
        dtype=torch.float32,
        use_fla_kernels=False,
    )
    pred = reloaded.decide(
        state="State text for training sample.",
        options=["Click", "Scroll", "Wait"],
        option_keys=["1", "2", "3"],
        instructions="Choose the matching option.",
        images=[str(data_dir / img_rel)],
    )
    assert pred["choice"] == "2"
    assert pred["choice_index"] == 1
