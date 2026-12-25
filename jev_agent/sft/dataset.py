"""Direct loader and length-windowed adaptive batcher for JevAgent-SFT datasets.

Reads standard ``train.jsonl`` (or ``.jsonl.gz``) + extracted ``images/`` directory,
supports source-level epoch upsampling (e.g. ``{"android_world": 2}`` for Mobile GUI),
builds deterministic length-windowed global batches, balances image and sequence
cost across distributed FSDP ranks, and forms left-padded token-budget microbatches.
"""

from __future__ import annotations

import gzip
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ..inference.decision_io import MAX_OPTIONS, decision_messages, normalize_question, options
from ..inference.modeling_jev import open_image


def build_default_codes(tokenizer: Any, count: int = MAX_OPTIONS) -> tuple[list[str], list[int]]:
    """Generate 255 single-token alphabetic option codes (A..Z, AA..ZZ) verified against ``tokenizer``."""
    codes: list[str] = []
    token_ids: list[int] = []
    seen_ids: set[int] = set()

    def _candidates():
        for i in range(26):
            yield chr(ord("A") + i)
        for i in range(26):
            for j in range(26):
                yield chr(ord("A") + i) + chr(ord("A") + j)
        for i in range(26):
            for j in range(26):
                for k in range(26):
                    yield chr(ord("A") + i) + chr(ord("A") + j) + chr(ord("A") + k)

    for cand in _candidates():
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen_ids:
            codes.append(cand)
            token_ids.append(int(ids[0]))
            seen_ids.add(int(ids[0]))
            if len(codes) == count:
                return codes, token_ids
    raise RuntimeError(f"Could not find {count} distinct single-token alphabetic codes in tokenizer.")


@dataclass(frozen=True)
class SampleIndexEntry:
    row_idx: int
    sample_id: str
    source: str
    estimated_length: int
    image_count: int


class SFTDataset:
    """In-memory index over ``JevAgent-SFT/<subset>/train.jsonl`` with on-demand image loading."""

    def __init__(
        self,
        data_dir: Path,
        *,
        jsonl_name: str = "train.jsonl",
        image_root: Path | None = None,
        source_weights: Mapping[str, int] | None = None,
        max_samples: int | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        jsonl_path = self.data_dir / jsonl_name if not Path(jsonl_name).is_absolute() else Path(jsonl_name)
        if not jsonl_path.is_file() and (self.data_dir / "train.jsonl.gz").is_file() and jsonl_name == "train.jsonl":
            jsonl_path = self.data_dir / "train.jsonl.gz"
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Missing SFT JSONL file: {jsonl_path}")

        self.jsonl_path = jsonl_path
        self.image_root = Path(image_root) if image_root is not None else self.jsonl_path.parent
        self.source_weights = {str(k): int(v) for k, v in (source_weights or {}).items()}
        if any(v < 1 for v in self.source_weights.values()):
            raise ValueError("source_weights entries must be positive integers.")

        self._offsets: list[int] = []
        self._gzip_lines: list[bytes] | None = None
        self.entries: list[SampleIndexEntry] = []

        if self.jsonl_path.name.endswith(".gz"):
            self._gzip_lines = []
            with gzip.open(self.jsonl_path, "rb") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    idx = len(self._gzip_lines)
                    self._gzip_lines.append(raw)
                    self._index_raw_line(idx, raw)
                    if max_samples is not None and idx + 1 >= max_samples:
                        break
        else:
            with self.jsonl_path.open("rb") as f:
                while True:
                    offset = f.tell()
                    raw = f.readline()
                    if not raw:
                        break
                    if not raw.strip():
                        continue
                    idx = len(self._offsets)
                    self._offsets.append(offset)
                    self._index_raw_line(idx, raw)
                    if max_samples is not None and idx + 1 >= max_samples:
                        break

        if not self.entries:
            raise ValueError(f"No training records found in {self.jsonl_path}")

    def _index_raw_line(self, row_idx: int, raw: bytes) -> None:
        obj = json.loads(raw)
        sample_id = str(obj["id"])
        source = str(obj.get("source", "default"))
        images = obj.get("images") or []
        target = obj["target"]
        if not 1 <= len(target) <= MAX_OPTIONS:
            raise ValueError(f"Sample {sample_id!r} has invalid target length {len(target)}.")
        q = normalize_question(obj["question"])
        n_opts = len(options(q)[0])
        if len(target) != n_opts:
            raise ValueError(
                f"Sample {sample_id!r} supervision must contain one probability per option "
                f"(got {len(target)} target values for {n_opts} options)."
            )
        total_mass = sum(float(v) for v in target)
        if not math.isfinite(total_mass) or abs(total_mass - 1.0) > 1e-4 or any(float(v) < 0 for v in target):
            raise ValueError(f"Sample {sample_id!r} target must be a valid probability distribution summing to 1.")

        # Fast char-based token estimate (+ ~1024 tokens per image) for window sorting & shard balancing.
        est_tokens = 256 + len(raw) // 3 + 1024 * len(images)
        repeats = self.source_weights.get(source, 1)
        for rep in range(repeats):
            sid = sample_id if rep == 0 else f"{sample_id}#rep{rep + 1}"
            self.entries.append(
                SampleIndexEntry(
                    row_idx=row_idx,
                    sample_id=sid,
                    source=source,
                    estimated_length=est_tokens,
                    image_count=len(images),
                )
            )

    @property
    def unique_rows(self) -> int:
        return len(self._gzip_lines) if self._gzip_lines is not None else len(self._offsets)

    def __len__(self) -> int:
        return len(self.entries)

    def read_record(self, entry: SampleIndexEntry) -> dict[str, Any]:
        if self._gzip_lines is not None:
            raw = self._gzip_lines[entry.row_idx]
        else:
            with self.jsonl_path.open("rb") as f:
                f.seek(self._offsets[entry.row_idx])
                raw = f.readline()
        row = json.loads(raw)
        row["id"] = entry.sample_id
        return row


def build_epoch_plan(
    entries: Sequence[SampleIndexEntry],
    *,
    epochs: int,
    global_batch_size: int,
    seed: int = 20260920,
    length_window: int = 8192,
) -> list[dict[str, Any]]:
    """Build deterministic length-windowed global step batches across epochs.

    Build deterministic batches using shuffled length windows.
    1. Shuffle the full epoch entry list with ``seed + 100003 * epoch``.
    2. Partition into ``length_window``-sized windows and sort each window by ``(estimated_length, sample_id)``.
    3. Slice into ``global_batch_size`` steps and shuffle step order with ``epoch_seed + 71``.
    """
    if epochs < 1 or global_batch_size < 1 or length_window < 1:
        raise ValueError("epochs, global_batch_size, and length_window must be >= 1.")

    plan: list[dict[str, Any]] = []
    step_idx = 0
    base_entries = list(entries)

    for ep in range(epochs):
        epoch_seed = seed + 100003 * ep
        shuffled = base_entries.copy()
        random.Random(epoch_seed).shuffle(shuffled)

        epoch_batches: list[list[SampleIndexEntry]] = []
        for win_start in range(0, len(shuffled), length_window):
            window = shuffled[win_start : win_start + length_window]
            window.sort(key=lambda e: (e.estimated_length, e.sample_id))
            for b_start in range(0, len(window), global_batch_size):
                epoch_batches.append(window[b_start : b_start + global_batch_size])

        random.Random(epoch_seed + 71).shuffle(epoch_batches)
        for batch_entries in epoch_batches:
            plan.append(
                {
                    "step": step_idx,
                    "epoch": ep + 1,
                    "global_count": len(batch_entries),
                    "any_image": any(e.image_count > 0 for e in batch_entries),
                    "entries": batch_entries,
                }
            )
            step_idx += 1
    return plan


def balanced_shards(entries: Sequence[SampleIndexEntry], world_size: int) -> list[list[SampleIndexEntry]]:
    """Balance image work first, then quadratic sequence cost, across ``world_size`` ranks."""
    if not entries or world_size < 1:
        raise ValueError("Nonempty batch and positive world_size required.")
    capacities = [len(entries) // world_size + (r < len(entries) % world_size) for r in range(world_size)]
    shards: list[list[SampleIndexEntry]] = [[] for _ in range(world_size)]
    vision_load = [0] * world_size
    seq_load = [0] * world_size

    ordered = sorted(entries, key=lambda e: (-e.image_count, -e.estimated_length, e.sample_id))
    for entry in ordered:
        rank = min(
            (r for r in range(world_size) if len(shards[r]) < capacities[r]),
            key=lambda r: (vision_load[r], seq_load[r], len(shards[r]), r),
        )
        shards[rank].append(entry)
        vision_load[rank] += entry.image_count * 1024
        seq_load[rank] += entry.estimated_length ** 2
    return shards


def plan_microbatches(
    encoded_rows: Sequence[dict[str, Any]],
    *,
    token_budget: int,
    micro_batch_size: int,
    max_input_length: int,
    pad_multiple: int = 128,
) -> list[list[dict[str, Any]]]:
    """Pack encoded rank-local rows into padded token-budget microbatches."""
    ordered = sorted(encoded_rows, key=lambda r: (-len(r["input_ids"]), r["id"]))
    batches: list[list[dict[str, Any]]] = []
    for row in ordered:
        seq_len = len(row["input_ids"])
        if seq_len > max_input_length:
            raise ValueError(f"Sample {row['id']!r} length ({seq_len}) exceeds max_input_length ({max_input_length}); no truncation.")
        padded_width = math.ceil(seq_len / pad_multiple) * pad_multiple
        if padded_width > token_budget:
            batches.append([row])
            continue
        if (
            not batches
            or len(batches[-1]) >= micro_batch_size
            or (len(batches[-1]) + 1) * (math.ceil(len(batches[-1][0]["input_ids"]) / pad_multiple) * pad_multiple) > token_budget
        ):
            batches.append([])
        batches[-1].append(row)
    return batches


class BatchCollator:
    """Tokenizes and collates on-demand SFT records into left-padded tensors."""

    def __init__(
        self,
        processor: Any,
        codes: Sequence[str],
        image_root: Path,
        *,
        image_min_pixels: int = 65536,
        image_max_pixels: int = 1638400,
        max_input_length: int = 16384,
        pad_token_id: int | None = None,
        pad_multiple: int = 128,
        pixel_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.processor = processor
        self.processor.tokenizer.padding_side = "left"
        if hasattr(self.processor, "image_processor") and self.processor.image_processor is not None:
            self.processor.image_processor.size = {
                "shortest_edge": int(image_min_pixels),
                "longest_edge": int(image_max_pixels),
            }
        self.codes = list(codes)
        self.image_root = Path(image_root)
        self.max_input_length = int(max_input_length)
        tok_pad = self.processor.tokenizer.pad_token_id
        if tok_pad is None:
            tok_pad = self.processor.tokenizer.eos_token_id
        self.pad_token_id = int(tok_pad if pad_token_id is None else pad_token_id)
        self.pad_multiple = max(1, int(pad_multiple))
        self.pixel_dtype = pixel_dtype

    def encode_row(self, row: dict[str, Any]) -> dict[str, Any]:
        sample_id = str(row.get("id", "<unknown>"))
        q = normalize_question(row["question"])
        n_opts = len(options(q)[0])
        if len(row["target"]) != n_opts:
            raise ValueError(
                f"Sample {sample_id!r} supervision must contain one probability per option "
                f"(got {len(row['target'])} target values for {n_opts} options)."
            )
        image_refs = row.get("images") or []
        messages = decision_messages({"state": row["state"], "question": q, "images": image_refs}, self.codes)
        rendered = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        loaded_images = [open_image(ref, self.image_root) for ref in image_refs]
        try:
            encoded = self.processor(text=[rendered], images=loaded_images or None, return_tensors="pt")
        finally:
            for im in loaded_images:
                im.close()

        input_ids = encoded["input_ids"][0].tolist()
        if len(input_ids) > self.max_input_length:
            raise ValueError(
                f"Sample {row['id']!r} tokenized length ({len(input_ids)}) exceeds max_input_length ({self.max_input_length}); no truncation."
            )
        item: dict[str, Any] = {
            "id": str(row["id"]),
            "input_ids": input_ids,
            "target": [float(v) for v in row["target"]],
        }
        if "mm_token_type_ids" in encoded:
            item["mm_token_type_ids"] = encoded["mm_token_type_ids"][0].tolist()
        if loaded_images:
            item["pixel_values"] = encoded["pixel_values"].to(self.pixel_dtype)
            item["image_grid_thw"] = encoded["image_grid_thw"].tolist()
        return item

    def collate(self, rows: Sequence[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, int]:
        lengths = [len(r["input_ids"]) for r in rows]
        width = math.ceil(max(lengths) / self.pad_multiple) * self.pad_multiple
        bsz = len(rows)

        inputs: dict[str, torch.Tensor] = {
            "input_ids": torch.full((bsz, width), self.pad_token_id, dtype=torch.long),
            "attention_mask": torch.zeros((bsz, width), dtype=torch.long),
        }
        if any("mm_token_type_ids" in r for r in rows):
            inputs["mm_token_type_ids"] = torch.zeros((bsz, width), dtype=torch.long)

        target = torch.zeros((bsz, MAX_OPTIONS), dtype=torch.float32)
        counts: list[int] = []
        pixels: list[torch.Tensor] = []
        grids: list[list[int]] = []

        for i, (r, n) in enumerate(zip(rows, lengths)):
            inputs["input_ids"][i, -n:] = torch.tensor(r["input_ids"], dtype=torch.long)
            inputs["attention_mask"][i, -n:] = 1
            if "mm_token_type_ids" in inputs:
                mm = r.get("mm_token_type_ids") or [0] * n
                inputs["mm_token_type_ids"][i, -n:] = torch.tensor(mm, dtype=torch.long)
            if "pixel_values" in r:
                pixels.append(r["pixel_values"].to(self.pixel_dtype))
                grids.extend(r["image_grid_thw"])
            n_opts = len(r["target"])
            counts.append(n_opts)
            target[i, :n_opts] = torch.tensor(r["target"], dtype=torch.float32)

        if pixels:
            inputs["pixel_values"] = torch.cat(pixels, dim=0)
            inputs["image_grid_thw"] = torch.tensor(grids, dtype=torch.long)

        return inputs, target, torch.tensor(counts, dtype=torch.long), sum(lengths)
