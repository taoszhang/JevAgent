"""Offline AndroidControl High-Level step evaluation for JevAgent GUI models.

Evaluates a JSONL / JSONL.GZ file of AndroidControl test steps using:
1. JevAgent single-forward-pass candidate scoring (``mobile_gui``)
2. Optional OpenAI-compatible VLM parameter completion for ``input_text`` / ``open_app``
   (e.g. ``Qwen/Qwen3.5-9B`` served via vLLM or SGLang; pass ``--skip-helper`` to
   evaluate JevAgent action selection & UI grounding without an external VLM)
3. Both strict raw-step matching and MobileRL Table-8 step accuracy metrics.

Accepted input JSONL record formats (one JSON object per line):
- Pre-rendered ``mobile_gui`` test record:
  ``{"id": "...", "request": {"state": "...", "question": {...}, "images": ["..."]}, "choices": [...], "reference": {...}, "reference_nodes": [...], "subsplits": [...]}``
- Raw observation record:
  ``{"id": "...", "goal": "...", "history": [...], "nodes": [...], "image": "...", "reference": {...}, "subsplits": [...]}``
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import torch
from PIL import Image

from ..harness.mobile_gui import (
    OpenAIParameterHelper,
    build_choices,
    candidate_action,
    fit_mobile_request,
)
from ..inference.decision_io import MAX_OPTIONS, decision_messages, normalize_question, options
from ..inference.modeling_jev import load_decision_model, open_image
from .android_control_metrics import score_mobilerl, score_step, summarize_android_control

VALID_REFERENCE_ACTIONS = frozenset(
    {
        "click",
        "long_press",
        "input_text",
        "open_app",
        "scroll",
        "navigate_back",
        "navigate_home",
        "wait",
    }
)


def _iter_jsonl(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _read_existing_results_crash_safe(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Read existing JSONL records by raw bytes, repairing mid-UTF8/JSON tail cuts or missing final newlines."""
    raw_bytes = path.read_bytes()
    if not raw_bytes.strip():
        return [], bool(raw_bytes)
    has_trailing_newline = raw_bytes.endswith(b"\n")
    raw_lines = raw_bytes.split(b"\n")
    if has_trailing_newline:
        raw_lines = raw_lines[:-1]
    records: list[dict[str, Any]] = []
    needs_rewrite = not has_trailing_newline
    for idx, chunk in enumerate(raw_lines):
        stripped = chunk.strip()
        if not stripped:
            continue
        is_unterminated_tail = (idx == len(raw_lines) - 1) and (not has_trailing_newline)
        try:
            text = stripped.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if is_unterminated_tail:
                needs_rewrite = True
                break
            raise ValueError(f"Corrupted JSON record on line {idx + 1} of {path}.") from None
        if not isinstance(obj, dict) or "id" not in obj:
            if is_unterminated_tail:
                needs_rewrite = True
                break
            raise ValueError(f"Invalid result record on line {idx + 1} of {path}.")
        records.append(obj)
    return records, needs_rewrite


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ordered_canonical(obj: Any, *, preserve_map_order: bool = False) -> Any:
    """Canonicalize JSON data while preserving ordered mapping keys (e.g. ``question.criteria``)."""
    if isinstance(obj, Mapping):
        if preserve_map_order:
            return [[str(k), _ordered_canonical(v)] for k, v in obj.items()]
        return {
            str(k): _ordered_canonical(v, preserve_map_order=(str(k) == "criteria"))
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_ordered_canonical(v, preserve_map_order=preserve_map_order) for v in obj]
    return obj


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(_ordered_canonical(obj), sort_keys=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _row_image_refs(raw_row: Mapping[str, Any]) -> list[Any]:
    if "request" in raw_row and isinstance(raw_row["request"], Mapping):
        return list(raw_row["request"].get("images") or [])
    if "image" in raw_row and raw_row["image"] is not None:
        return [raw_row["image"]]
    return list(raw_row.get("images") or [])


def _hash_single_image(value: Any, image_root: Path) -> str:
    """Hash an image reference using the exact same acceptance rules as ``open_image``."""
    if isinstance(value, Image.Image):
        rgb = value.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return "pil_sha256:" + _sha256_bytes(buf.getvalue())
    if isinstance(value, str) and value.startswith("data:image/"):
        payload = base64.b64decode(value.split(",", 1)[1], validate=True)
        with Image.open(io.BytesIO(payload)) as im:
            im.verify()
        return "data_sha256:" + _sha256_bytes(payload)
    if isinstance(value, (str, os.PathLike)):
        root = Path(image_root).resolve()
        resolved = (root / Path(value)).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Image path is outside the configured image root.")
        if not resolved.is_file():
            raise FileNotFoundError(f"Missing screenshot: {value}")
        h = hashlib.sha256()
        with resolved.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return "file_sha256:" + h.hexdigest()
    raise TypeError(f"Unsupported image reference type: {type(value).__name__}")


def _row_input_digest(raw_row: Mapping[str, Any], image_root: Path) -> str:
    """Compute per-sample content + screenshot digest stored alongside each result record."""
    img_digests = [_hash_single_image(ref, image_root) for ref in _row_image_refs(raw_row)]
    payload = {
        "row": _ordered_canonical(raw_row),
        "images": img_digests,
    }
    return _sha256_bytes(json.dumps(payload, sort_keys=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _tensor_digest(tensor: torch.Tensor) -> bytes:
    """Deterministic bit-level digest of any parameter/buffer tensor on its native device."""
    flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    n = flat.numel()
    header = f"{tuple(tensor.shape)}:{tensor.dtype}:{n}:".encode("utf-8")
    if n == 0:
        return hashlib.sha256(header).digest()
    width = 4096
    chunk_bytes = 4 * 1024 * 1024  # <=32 MB int64 temporary buffer per slice
    modulus = 1_000_000_007
    acc = torch.zeros(width, dtype=torch.int64, device=flat.device)
    block_offset = 0
    full_len = (n // width) * width
    for start in range(0, full_len, chunk_bytes):
        end = min(start + chunk_bytes, full_len)
        rows = flat[start:end].view(-1, width).to(torch.int64)
        weights = (
            (torch.arange(block_offset, block_offset + rows.shape[0], device=flat.device, dtype=torch.int64) + 1)
            * 104729
        ) % modulus
        acc = (acc + (rows * weights.unsqueeze(1)).sum(dim=0)) % modulus
        block_offset += rows.shape[0]
    h = hashlib.sha256(header)
    h.update(np.ascontiguousarray(acc.to("cpu").numpy()).tobytes())
    if full_len < n:
        h.update(np.ascontiguousarray(flat[full_len:].to("cpu").numpy()).tobytes())
    return h.digest()


def _model_fingerprint(model: Any) -> dict[str, Any]:
    cfg_dict = {
        k: v
        for k, v in model.config.to_dict().items()
        if k not in {"_name_or_path", "name_or_path", "_commit_hash"}
    }
    w_hash = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        w_hash.update(name.encode("utf-8") + b"\0")
        w_hash.update(_tensor_digest(state[name]))
    w_hash.update(
        json.dumps(
            {
                "codes": list(model.codes),
                "temperature": float(model.temperature),
                "max_length": int(model.max_length),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )

    tok = getattr(getattr(model, "processor", None), "tokenizer", None)
    tok_meta: dict[str, Any] = {}
    if tok is not None:
        vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
        vocab_bytes = json.dumps(sorted(vocab.items()), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        tok_meta = {
            "vocab_sha256": _sha256_bytes(vocab_bytes),
            "chat_template": getattr(tok, "chat_template", None),
            "special_tokens_map": getattr(tok, "special_tokens_map", None),
        }
    img_proc = getattr(getattr(model, "processor", None), "image_processor", None)
    img_meta: dict[str, Any] = {}
    if img_proc is not None and hasattr(img_proc, "to_dict"):
        img_meta = {
            k: v
            for k, v in img_proc.to_dict().items()
            if k not in {"_name_or_path", "name_or_path", "_processor_class"}
        }
    proc_sha = _sha256_bytes(
        json.dumps({"tokenizer": tok_meta, "image_processor": img_meta}, sort_keys=True, default=str, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    fp: dict[str, Any] = {
        "config_sha256": _sha256_bytes(_canonical_json_bytes(cfg_dict)),
        "processor_sha256": proc_sha,
        "weights_sha256": w_hash.hexdigest(),
        "parameter_tensors": len(state),
    }
    commit_hash = getattr(model.config, "_commit_hash", None)
    if isinstance(commit_hash, str) and commit_hash:
        fp["hub_commit_hash"] = commit_hash
    return fp


def _helper_fingerprint(
    *,
    skip_helper: bool,
    helper_base_url: str | None,
    helper_model: str | None,
    helper_prompt_version: str,
) -> dict[str, Any]:
    if skip_helper:
        return {"enabled": False, "endpoint_sha256": None, "model_sha256": None, "prompt_version": None}
    parsed = urlsplit(str(helper_base_url).strip())
    default_port = 443 if parsed.scheme == "https" else 80
    norm_endpoint = f"{parsed.scheme}://{(parsed.hostname or '').lower()}:{parsed.port or default_port}{parsed.path.rstrip('/')}"
    return {
        "enabled": True,
        "endpoint_sha256": _sha256_bytes(norm_endpoint.encode("utf-8")),
        "model_sha256": _sha256_bytes(str(helper_model).strip().encode("utf-8")),
        "prompt_version": str(helper_prompt_version),
    }


def _run_fingerprint(
    *,
    model: Any,
    rows: list[dict[str, Any]],
    max_length: int,
    skip_helper: bool,
    helper_base_url: str | None,
    helper_model: str | None,
    helper_prompt_version: str,
) -> dict[str, Any]:
    return {
        "format_version": 2,
        "scorer_version": 3,
        "protocol": "mobile_gui",
        "model": _model_fingerprint(model),
        "inputs_sha256": _sha256_bytes(_canonical_json_bytes(rows)),
        "sample_count": len(rows),
        "max_length": int(max_length),
        "helper": _helper_fingerprint(
            skip_helper=skip_helper,
            helper_base_url=helper_base_url,
            helper_model=helper_model,
            helper_prompt_version=helper_prompt_version,
        ),
    }


def _extract_reference(raw_row: Mapping[str, Any]) -> Mapping[str, Any]:
    sid = raw_row.get("id", "<unknown>")
    ref = raw_row.get("reference")
    if ref is None and isinstance(raw_row.get("evaluation"), Mapping):
        ref = raw_row["evaluation"].get("reference")
    if not isinstance(ref, Mapping) or ref.get("action_type") not in VALID_REFERENCE_ACTIONS:
        raise ValueError(
            f"Sample {sid!r} is missing a valid 'reference' object with a supported AndroidControl action_type."
        )
    return ref


def _validate_input_rows(rows: Sequence[Any]) -> None:
    if not rows:
        raise ValueError("Expected a nonempty evaluation file with unique IDs.")
    seen_ids: set[str] = set()
    for idx, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping) or "id" not in raw_row or str(raw_row["id"]).strip() == "":
            raise ValueError(f"Line {idx + 1} is missing a non-empty sample 'id'.")
        sid = str(raw_row["id"])
        if sid in seen_ids:
            raise ValueError(f"Duplicate sample ID {sid!r} in evaluation file.")
        seen_ids.add(sid)
        _extract_reference(raw_row)

        if "request" in raw_row and ("choices" in raw_row or "evaluation" in raw_row):
            req = raw_row["request"]
            if not isinstance(req, Mapping) or "state" not in req or "question" not in req:
                raise ValueError(f"Sample {sid!r} pre-rendered 'request' must contain 'state' and 'question'.")
            q = normalize_question(req["question"])
            if q["type"] != "choice":
                raise ValueError(f"Sample {sid!r} question type must be 'choice', got {q['type']!r}.")
            n_opts = len(options(q)[0])
            raw_choices = raw_row.get("choices")
            if raw_choices is None and isinstance(raw_row.get("evaluation"), Mapping):
                raw_choices = raw_row["evaluation"].get("choices")
            if not isinstance(raw_choices, Sequence) or isinstance(raw_choices, (str, bytes)):
                raise ValueError(f"Sample {sid!r} is missing a 'choices' action list.")
            if len(raw_choices) != n_opts:
                raise ValueError(
                    f"Sample {sid!r} has {n_opts} question option(s) but {len(raw_choices)} candidate action(s) in 'choices'."
                )
            for c in raw_choices:
                if not isinstance(c, Mapping) or "id" not in c or "action_type" not in c:
                    raise ValueError(f"Sample {sid!r} contains an invalid entry in 'choices'.")
        else:
            if not isinstance(raw_row.get("goal"), str) or not isinstance(raw_row.get("nodes"), Sequence) or isinstance(
                raw_row.get("nodes"), (str, bytes)
            ):
                raise ValueError(f"Sample {sid!r} raw observation must define string 'goal' and list 'nodes'.")
            if "choices" in raw_row:
                raw_choices = raw_row["choices"]
                if (
                    not isinstance(raw_choices, Sequence)
                    or isinstance(raw_choices, (str, bytes))
                    or not (1 <= len(raw_choices) <= MAX_OPTIONS)
                ):
                    raise ValueError(f"Sample {sid!r} custom 'choices' must contain 1..{MAX_OPTIONS} candidate actions.")
                for c in raw_choices:
                    if not isinstance(c, Mapping) or "id" not in c or "action_type" not in c:
                        raise ValueError(f"Sample {sid!r} contains an invalid entry in 'choices'.")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _prepare_eval_item(
    raw_row: dict[str, Any],
    *,
    model: Any,
    image_root: Path | None,
    max_length: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]:
    """Normalize either a raw UI observation row or a pre-rendered ``mobile_gui`` row and return its input digest."""
    eff_root = image_root if image_root is not None else Path(".")
    digest = _row_input_digest(raw_row, eff_root)

    if "request" in raw_row and ("choices" in raw_row or "evaluation" in raw_row):
        req = dict(raw_row["request"])
        choices = [dict(c) for c in (raw_row.get("choices") if "choices" in raw_row else raw_row["evaluation"]["choices"])]
        q = normalize_question(req["question"])
        if len(choices) != len(options(q)[0]):
            raise ValueError(
                f"Sample {raw_row.get('id')!r} has {len(options(q)[0])} question option(s) but {len(choices)} choices."
            )
        for img_ref in req.get("images") or []:
            with open_image(img_ref, image_root=image_root):
                pass
        ref_nodes = list(raw_row.get("reference_nodes") or raw_row.get("nodes") or [])
        return req, choices, ref_nodes, digest

    nodes = list(raw_row["nodes"])
    choices = [dict(c) for c in raw_row["choices"]] if "choices" in raw_row else build_choices(nodes)[0]
    img_ref = raw_row["image"] if "image" in raw_row else (raw_row.get("images") or [None])[0]
    if img_ref is None:
        raise ValueError(f"Row {raw_row.get('id')!r} is missing screenshot path ('image' or 'images').")

    with open_image(img_ref, image_root=image_root) as pil_im:
        w, h = pil_im.size
    p = model.processor.image_processor
    vision_tokens = p.get_number_of_image_patches(h, w, {}) // (p.merge_size ** 2)

    def _measure(candidate_req: dict[str, Any]) -> int:
        chat = decision_messages(candidate_req, model.codes)
        text = model.processor.tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        toks = model.processor.tokenizer.encode(text, add_special_tokens=False)
        return len(toks) - 1 + vision_tokens

    req, _ = fit_mobile_request(
        goal=raw_row["goal"],
        history=raw_row.get("history") or [],
        nodes=nodes,
        choices=choices,
        image=img_ref,
        measure_fn=_measure,
        step_instruction=raw_row.get("step_instruction"),
        limit=max_length,
    )
    q = normalize_question(req["question"])
    if len(choices) != len(options(q)[0]):
        raise ValueError(
            f"Sample {raw_row.get('id')!r} fitted question has {len(options(q)[0])} option(s) for {len(choices)} choices."
        )
    return req, choices, list(raw_row.get("reference_nodes") or nodes), digest


def _public_helper_label(helper_model: str | None, *, skip_helper: bool) -> str | None:
    if skip_helper or not helper_model:
        return None
    text = str(helper_model).strip()
    if Path(text).is_absolute() or Path(text).expanduser().exists():
        return "local"
    return text


def evaluate_android_control(
    *,
    model_name_or_path: str,
    input_path: Path,
    output_dir: Path,
    image_root: Path | None = None,
    batch_size: int = 4,
    max_length: int = 32768,
    helper_base_url: str | None = None,
    helper_model: str | None = None,
    helper_api_key: str | None = None,
    helper_prompt_version: str = "auto",
    skip_helper: bool = False,
    limit_samples: int | None = None,
    resume: bool = False,
    dtype: str = "auto",
    use_fla_kernels: bool = True,
) -> dict[str, Any]:
    if not skip_helper and not (helper_base_url and helper_model):
        raise ValueError(
            "Provide --helper-base-url and --helper-model (OpenAI-compatible VLM endpoint, e.g. Qwen/Qwen3.5-9B) "
            "for input_text/open_app completion, or pass --skip-helper for grounding/type-only evaluation."
        )
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if output_dir.is_symlink():
        raise FileExistsError("Refusing to write evaluation outputs through a symlinked directory.")

    results_file = output_dir / "results.jsonl"
    scores_file = output_dir / "scores.json"
    fingerprint_file = output_dir / "run_fingerprint.json"
    existing_artifacts = [
        p for p in (results_file, scores_file, fingerprint_file) if p.exists() or p.is_symlink()
    ]
    if not resume and existing_artifacts:
        raise FileExistsError(
            f"Existing evaluation artifact(s) found in {output_dir} ({existing_artifacts[0].name}); "
            "use a fresh --output-dir or pass --resume."
        )
    if resume and existing_artifacts and not fingerprint_file.is_file():
        raise ValueError(
            f"Cannot --resume in {output_dir}: missing run_fingerprint.json for existing evaluation artifacts."
        )

    all_rows = list(_iter_jsonl(input_path))
    if limit_samples is not None:
        all_rows = all_rows[: int(limit_samples)]
    _validate_input_rows(all_rows)
    row_by_id = {str(r["id"]): r for r in all_rows}
    resolved_root = image_root if image_root is not None else input_path.parent

    helper = (
        None
        if skip_helper
        else OpenAIParameterHelper(
            base_url=str(helper_base_url),
            model=str(helper_model),
            api_key=helper_api_key,
            prompt_version=helper_prompt_version,
        )
    )

    try:
        model = load_decision_model(model_name_or_path, dtype=dtype, use_fla_kernels=use_fla_kernels)
        current_fp = _run_fingerprint(
            model=model,
            rows=all_rows,
            max_length=max_length,
            skip_helper=skip_helper,
            helper_base_url=helper_base_url,
            helper_model=helper_model,
            helper_prompt_version=helper_prompt_version,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        completed_by_id: dict[str, dict[str, Any]] = {}
        if resume and (results_file.is_file() or fingerprint_file.is_file()):
            saved_fp = json.loads(fingerprint_file.read_text(encoding="utf-8"))
            if saved_fp != current_fp:
                raise ValueError(
                    "Cannot --resume: model weights/config, input rows/option order, scoring protocol, "
                    "or helper configuration do not match the existing output directory."
                )
            if results_file.is_file():
                prior_records, dropped_tail = _read_existing_results_crash_safe(results_file)
                needs_rewrite = dropped_tail
                seen_in_file: set[str] = set()
                for r in prior_records:
                    rid = str(r["id"])
                    if rid not in row_by_id:
                        raise ValueError(f"Cannot --resume: unexpected record ID {rid!r} in {results_file}.")
                    if rid in seen_in_file:
                        needs_rewrite = True
                    seen_in_file.add(rid)
                    if r.get("error") is not None:
                        needs_rewrite = True
                        completed_by_id.pop(rid, None)
                        continue
                    saved_digest = r.get("input_digest")
                    if not isinstance(saved_digest, str) or not saved_digest:
                        # Record pre-dates per-row digest or lost metadata; recompute cleanly.
                        needs_rewrite = True
                        continue
                    try:
                        actual_digest = _row_input_digest(row_by_id[rid], resolved_root)
                    except Exception as exc:
                        raise ValueError(
                            f"Cannot --resume: screenshot for previously completed sample {rid!r} is no longer readable."
                        ) from exc
                    if actual_digest != saved_digest:
                        raise ValueError(
                            f"Cannot --resume: input or screenshot content for sample {rid!r} changed since evaluation."
                        )
                    completed_by_id[rid] = r
                if needs_rewrite:
                    _atomic_write_jsonl(
                        results_file,
                        [completed_by_id[str(r["id"])] for r in all_rows if str(r["id"]) in completed_by_id],
                    )

        _atomic_write_json(fingerprint_file, current_fp)

        pending = [r for r in all_rows if str(r["id"]) not in completed_by_id]
        started = time.time()

        with results_file.open("a", encoding="utf-8", buffering=1) as out_f:
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                prepared: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], str]] = []
                valid_reqs: list[dict[str, Any]] = []
                valid_indices: list[int] = []

                for idx, row in enumerate(chunk):
                    try:
                        req, choices, ref_nodes, row_digest = _prepare_eval_item(
                            row,
                            model=model,
                            image_root=resolved_root,
                            max_length=max_length,
                        )
                        prepared.append((row, req, choices, ref_nodes, row_digest))
                        valid_reqs.append(req)
                        valid_indices.append(idx)
                    except Exception as exc:
                        prepared.append((row, {}, [], [], ""))
                        rec = _build_error_record(row, f"prepare_error:{type(exc).__name__}")
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        completed_by_id[str(row["id"])] = rec

                if not valid_reqs:
                    continue

                try:
                    batch_decisions = model.decide_batch(
                        valid_reqs,
                        batch_size=len(valid_reqs),
                        max_length=max_length,
                        image_root=resolved_root,
                    )
                    decision_map = dict(zip(valid_indices, batch_decisions))
                except Exception:
                    decision_map = {}
                    for idx in valid_indices:
                        row, req, _, _, _ = prepared[idx]
                        try:
                            decision_map[idx] = model.decide(
                                state=req["state"],
                                question=req["question"],
                                images=req.get("images"),
                                max_length=max_length,
                                image_root=resolved_root,
                            )
                        except Exception as exc:
                            rec = _build_error_record(row, f"decision_error:{type(exc).__name__}")
                            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            out_f.flush()
                            completed_by_id[str(row["id"])] = rec

                for idx, dec in decision_map.items():
                    row, req, choices, ref_nodes, row_digest = prepared[idx]
                    choice_idx = int(dec["choice_index"])
                    if not (0 <= choice_idx < len(choices)):
                        rec = _build_error_record(row, "decision_error:ChoiceIndexOutOfRange")
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        completed_by_id[str(row["id"])] = rec
                        continue
                    selected_choice = choices[choice_idx]
                    op = selected_choice["action_type"]
                    helper_info: dict[str, Any] | None = None
                    error_msg: str | None = None
                    payload_val: str | None = None

                    if op in ("input_text", "open_app"):
                        if helper is None:
                            payload_val = ""
                            helper_info = {"attempted": False, "skipped": True}
                        else:
                            try:
                                loaded_imgs = [open_image(im, resolved_root) for im in (req.get("images") or [])]
                                try:
                                    completed_helper = helper.complete(
                                        state=req["state"],
                                        operation=op,
                                        images=loaded_imgs,
                                    )
                                finally:
                                    for im in loaded_imgs:
                                        im.close()
                                helper_info = {"attempted": True, "failed": False, **completed_helper}
                                payload_val = completed_helper["value"]
                            except Exception as exc:
                                error_msg = f"helper_error:{type(exc).__name__}"
                                helper_info = {
                                    "attempted": True,
                                    "failed": True,
                                    "error": type(exc).__name__,
                                }

                    if error_msg is not None:
                        rec = _build_error_record(
                            row,
                            error_msg,
                            choice_id=selected_choice["id"],
                            helper=helper_info,
                        )
                    else:
                        prediction = candidate_action(selected_choice, payload=payload_val)
                        ref = dict(_extract_reference(row))
                        subsplits = row.get("subsplits") or (
                            row["evaluation"].get("subsplits") if isinstance(row.get("evaluation"), Mapping) else None
                        ) or []
                        strict_res = score_step(prediction, ref, ref_nodes or [])
                        mrl_res = score_mobilerl(prediction, ref, selected_choice, technical_error=False)
                        rec = {
                            "id": str(row["id"]),
                            "input_digest": row_digest,
                            "choice_id": selected_choice["id"],
                            "choice_index": choice_idx,
                            "selected_choice": selected_choice,
                            "prediction": prediction,
                            "reference": ref,
                            "subsplits": list(subsplits),
                            "confidence": dec["confidence"],
                            "input_tokens": dec["input_tokens"],
                            "helper": helper_info,
                            "error": None,
                            "strict_score": strict_res,
                            "mobilerl_score": mrl_res,
                            "mobilerl_f1_gt_score": mrl_res,
                        }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    completed_by_id[str(row["id"])] = rec
    finally:
        if helper is not None:
            helper.close()

    ordered_records = [completed_by_id[str(r["id"])] for r in all_rows if str(r["id"]) in completed_by_id]
    summary = summarize_android_control(ordered_records, expected=len(all_rows))
    summary.update(
        benchmark="AndroidControl-HighLevel",
        protocol="mobile_gui",
        model="local" if Path(model_name_or_path).expanduser().exists() else str(model_name_or_path),
        parameter_completion=not skip_helper,
        helper_model=_public_helper_label(helper_model, skip_helper=skip_helper),
        helper_prompt_version=None if skip_helper else helper_prompt_version,
        wall_seconds=round(time.time() - started, 2),
    )
    _atomic_write_json(scores_file, summary)
    print(
        json.dumps(
            {
                "event": "android_control_eval_complete",
                "complete": summary["complete"],
                "processed": summary["processed"],
                "succeeded": summary["succeeded"],
                "failed": summary["failed"],
                "overall_mobilerl_percent": summary["overall_mobilerl_percent"],
                "ood_mean_mobilerl_percent": summary["ood_mean_mobilerl_percent"],
                "overall_type_accuracy_percent": summary["overall_type_accuracy_percent"],
                "wall_seconds": summary["wall_seconds"],
            }
        ),
        flush=True,
    )
    if summary["groups"]["all"]["technical_errors"] == len(all_rows):
        raise RuntimeError("All AndroidControl samples failed. Check the input format and results.jsonl.")
    return summary


def _build_error_record(
    row: Mapping[str, Any],
    error: str,
    choice_id: int | None = None,
    helper: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ref = dict(_extract_reference(row))
    subsplits = row.get("subsplits") or (
        row["evaluation"].get("subsplits") if isinstance(row.get("evaluation"), Mapping) else None
    ) or []
    return {
        "id": str(row["id"]),
        "choice_id": choice_id,
        "prediction": None,
        "reference": ref,
        "subsplits": list(subsplits),
        "helper": helper,
        "error": error,
        "strict_score": {"correct": False, "same_type_correct": False, "reason": "technical_error"},
        "mobilerl_score": {"correct": False, "reason": "technical_error"},
        "mobilerl_f1_gt_score": {"correct": False, "reason": "technical_error"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline AndroidControl evaluation with a JevAgent GUI checkpoint.")
    parser.add_argument("--model", required=True, help="Local path or HF repo ID (e.g. taoszhang/JevAgent-GUI-RL-27B)")
    parser.add_argument("--inputs", type=Path, required=True, help="AndroidControl test JSONL / JSONL.GZ file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for results.jsonl and scores.json")
    parser.add_argument("--image-root", type=Path, help="Base directory for relative screenshot paths (defaults to --inputs parent)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--helper-base-url", default=os.getenv("HELPER_BASE_URL"), help="OpenAI-compatible VLM endpoint base URL (e.g. http://127.0.0.1:8000/v1)")
    parser.add_argument("--helper-model", default=os.getenv("HELPER_MODEL"), help="Served VLM model name (e.g. Qwen/Qwen3.5-9B)")
    parser.add_argument("--helper-prompt-version", default="auto", choices=("auto", "concise", "guided"))
    parser.add_argument("--skip-helper", action="store_true", help="Skip external VLM parameter helper (evaluate action type & grounding only)")
    parser.add_argument("--limit-samples", type=int, help="Optional cap on evaluated samples for quick smoke checks")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing partial results.jsonl")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--no-fla", action="store_true")
    args = parser.parse_args()

    if not args.skip_helper:
        if bool(args.helper_base_url) != bool(args.helper_model):
            parser.error("Set both the helper URL and model, or use --skip-helper.")
        if not args.helper_base_url:
            args.skip_helper = True
            print("Parameter helper disabled. Free-form text and app names will be empty.")
    evaluate_android_control(
        model_name_or_path=args.model,
        input_path=args.inputs,
        output_dir=args.output_dir,
        image_root=args.image_root,
        batch_size=args.batch_size,
        max_length=args.max_length,
        helper_base_url=args.helper_base_url,
        helper_model=args.helper_model,
        helper_prompt_version=args.helper_prompt_version,
        skip_helper=args.skip_helper,
        limit_samples=args.limit_samples,
        resume=args.resume,
        dtype=args.dtype,
        use_fla_kernels=not args.no_fla,
    )


if __name__ == "__main__":
    main()
