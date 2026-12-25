"""Offline checks for local inference, evaluation and export boundaries."""

import base64
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from safetensors.torch import load_file, save_file

from jev_agent.evaluation.android_control_eval import evaluate_android_control
from jev_agent.harness.mobile_gui import OpenAIParameterHelper
from jev_agent.inference.modeling_jev import open_image
from jev_agent.inference.server import BatchingDecisionEngine, serve
from jev_agent.sft.dataset import BatchCollator, SFTDataset
from jev_agent.sft.export import export_hf_checkpoint
from .test_decision_io_and_model import build_tiny_jev_checkpoint


def test_dataset_image_paths_stay_in_root(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    outside = tmp_path / "other.png"
    Image.new("RGB", (12, 12)).save(outside)
    (root / "link.png").symlink_to(outside)
    for path in (outside, "link.png", "../other.png"):
        with pytest.raises(ValueError, match="image root"):
            open_image(path, root)


def test_helper_only_uses_its_own_key(monkeypatch):
    monkeypatch.delenv("JEVAGENT_HELPER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    helper = OpenAIParameterHelper("http://127.0.0.1:8000/v1", "demo")
    calls = []

    def respond(req, timeout):
        calls.append(req.get_header("Authorization"))
        reply = {"choices": [{"message": {"content": json.dumps({"text": "hello"})}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(helper._opener, "open", respond)
    try:
        result = helper.complete(state="Type hello", operation="input_text", images=[Image.new("RGB", (4, 4))])
        assert result["value"] == "hello"
        assert "raw" not in result
        assert calls == [None]
    finally:
        helper.close()
    with pytest.raises(ValueError):
        OpenAIParameterHelper("http://example.invalid/v1", "demo")


def test_local_server_rejects_public_bind_and_hides_model_errors():
    with pytest.raises(ValueError, match="loopback"):
        serve("demo", host="example.invalid")

    def fail(*args, **kwargs):
        raise ValueError("private input")

    engine = BatchingDecisionEngine(SimpleNamespace(decide_batch=fail), max_batch_size=1)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="PNG")
    request = {"state": "test", "options": ["Wait"], "images_base64": [base64.b64encode(buf.getvalue()).decode()]}
    try:
        assert engine.submit(request) == (500, {"error": "decision_failed"})
    finally:
        engine.close()
    assert engine.submit(request)[0] == 503


def test_export_preserves_previous_outputs(tmp_path):
    import torch

    dest = tmp_path / "export"
    dest.mkdir()
    record = dest / "config.json"
    record.write_text("{}")
    with pytest.raises(FileExistsError):
        export_hf_checkpoint(torch.nn.Linear(2, 2), template_dir=tmp_path, output_dir=dest,
                             decision_config={}, max_length=1024)
    assert record.read_text() == "{}"


def test_target_width_matches_options(tmp_path):
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    collator = BatchCollator(processor, ["A", "B"], image_root=tmp_path)
    with pytest.raises(ValueError, match="probability per option"):
        collator.encode_row({"id": "bad-row-42", "question": {"options": ["Wait", "Go", "Stop"]}, "target": [1, 0]})

    bad_dir = tmp_path / "bad_sft"
    bad_dir.mkdir()
    (bad_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "bad-row-42",
                "state": "s",
                "question": {"type": "choice", "options": ["Wait", "Go", "Stop"]},
                "target": [1.0, 0.0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bad-row-42"):
        SFTDataset(bad_dir)


def test_android_control_empty_nodes_resume_fingerprint_and_error_retry(tmp_path):
    ckpt = build_tiny_jev_checkpoint(tmp_path / "tiny_gui", readout_dtype="float32")
    data_dir = tmp_path / "ac_data"
    data_dir.mkdir()
    img1 = data_dir / "s1.png"
    img2 = data_dir / "s2.png"
    Image.new("RGB", (64, 64), color=(30, 60, 90)).save(img1)

    # Pre-rendered single-choice scroll record with NO reference_nodes (empty nodes=[]),
    # plus a second record whose image is initially missing.
    def _scroll_row(row_id: str, image_name: str, ref_dir: str = "left") -> dict:
        return {
            "id": row_id,
            "request": {
                "state": "User goal: Scroll left.",
                "images": [image_name],
                "question": {"type": "choice", "options": ["Scroll left", "Wait"], "option_keys": ["1", "2"]},
            },
            "choices": [
                {"id": 1, "action_type": "scroll", "direction": "left", "description": "Scroll left"},
                {"id": 2, "action_type": "scroll", "direction": "left", "description": "Scroll left"},
            ],
            "reference": {"action_type": "scroll", "direction": ref_dir},
            "reference_nodes": [],
            "subsplits": ["app_unseen", "task_unseen", "category_unseen"],
        }

    inputs_jsonl = data_dir / "test.jsonl"

    # 1) All samples failing must record complete=False and raise RuntimeError.
    inputs_jsonl.write_text(json.dumps(_scroll_row("only_missing", "missing.png")) + "\n", encoding="utf-8")
    all_fail_out = tmp_path / "out_all_fail"
    with pytest.raises(RuntimeError, match="All AndroidControl samples failed"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=inputs_jsonl,
            output_dir=all_fail_out,
            skip_helper=True,
            dtype="float32",
            use_fla_kernels=False,
        )
    fail_scores = json.loads((all_fail_out / "scores.json").read_text(encoding="utf-8"))
    assert fail_scores["complete"] is False
    assert fail_scores["failed"] == 1
    assert fail_scores["succeeded"] == 0

    # 2) Partial failure (s1 succeeds with empty nodes -> strict 100% on s1; s2 missing image -> complete=False),
    #    followed by restoring s2.png and resuming -> s2 is retried and complete becomes True.
    inputs_jsonl.write_text(
        json.dumps(_scroll_row("s1", "s1.png", "left")) + "\n"
        + json.dumps(_scroll_row("s2", "s2.png", "left")) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_partial"
    partial_summary = evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=inputs_jsonl,
        output_dir=out_dir,
        skip_helper=True,
        dtype="float32",
        use_fla_kernels=False,
    )
    assert partial_summary["complete"] is False
    assert partial_summary["processed"] == 2
    assert partial_summary["succeeded"] == 1
    assert partial_summary["failed"] == 1
    assert partial_summary["overall_strict_percent"] == 50.0  # s1 strict_score is True despite empty nodes!

    # Restore missing s2.png and --resume: s2 must be retried and succeed.
    Image.new("RGB", (64, 64), color=(120, 80, 40)).save(img2)
    resumed_summary = evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=inputs_jsonl,
        output_dir=out_dir,
        skip_helper=True,
        resume=True,
        dtype="float32",
        use_fla_kernels=False,
    )
    assert resumed_summary["complete"] is True
    assert resumed_summary["succeeded"] == 2
    assert resumed_summary["failed"] == 0
    assert resumed_summary["overall_strict_percent"] == 100.0
    assert resumed_summary["overall_mobilerl_percent"] == 100.0
    saved_lines = [json.loads(x) for x in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(saved_lines) == 2 and all(r["error"] is None for r in saved_lines)

    # 3) Modifying input reference while keeping the same IDs must be rejected on --resume.
    inputs_jsonl.write_text(
        json.dumps(_scroll_row("s1", "s1.png", "right")) + "\n"
        + json.dumps(_scroll_row("s2", "s2.png", "left")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cannot --resume"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=inputs_jsonl,
            output_dir=out_dir,
            skip_helper=True,
            resume=True,
            dtype="float32",
            use_fla_kernels=False,
        )


def test_android_control_backbone_helper_criteria_and_crash_resume(tmp_path):
    ckpt = build_tiny_jev_checkpoint(tmp_path / "base_ckpt", readout_dtype="float32")
    img_path = tmp_path / "ui.png"
    Image.new("RGB", (96, 96), color=(240, 240, 240)).save(img_path)

    base_row = {
        "id": "0",
        "request": {
            "state": "Test",
            "question": {"type": "choice", "options": ["left"]},
            "images": ["ui.png"],
        },
        "choices": [{"id": 1, "action_type": "scroll", "direction": "left", "description": "Left"}],
        "reference": {"action_type": "scroll", "direction": "left"},
        "nodes": [],
    }

    # 1) Backbone-only weight change (same config & readout) must reject --resume
    in_bb = tmp_path / "bb.jsonl"
    in_bb.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
    out_bb = tmp_path / "out_bb"
    assert evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=in_bb,
        output_dir=out_bb,
        skip_helper=True,
        batch_size=1,
        dtype="float32",
        use_fla_kernels=False,
    )["complete"]
    alt_ckpt = tmp_path / "alt_ckpt"
    shutil.copytree(ckpt, alt_ckpt)
    shard = next(alt_ckpt.glob("model*.safetensors"))
    state = load_file(str(shard))
    state["language_model.norm.weight"] = -2.0 - state["language_model.norm.weight"]
    save_file(state, str(shard), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="Cannot --resume"):
        evaluate_android_control(
            model_name_or_path=str(alt_ckpt),
            input_path=in_bb,
            output_dir=out_bb,
            skip_helper=True,
            resume=True,
            batch_size=1,
            dtype="float32",
            use_fla_kernels=False,
        )

    # 2) Helper namespace / endpoint change must reject --resume
    out_helper_ns = tmp_path / "out_helper_ns"
    assert evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=in_bb,
        output_dir=out_helper_ns,
        skip_helper=False,
        helper_base_url="http://127.0.0.1:1/v1",
        helper_model="first/checkpoint",
        batch_size=1,
        dtype="float32",
        use_fla_kernels=False,
    )["complete"]
    with pytest.raises(ValueError, match="Cannot --resume"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=in_bb,
            output_dir=out_helper_ns,
            skip_helper=False,
            helper_base_url="http://127.0.0.1:1/v1",
            helper_model="second/checkpoint",
            resume=True,
            batch_size=1,
            dtype="float32",
            use_fla_kernels=False,
        )

    # 3) Reordered choice criteria dict must reject --resume
    crit_row = json.loads(json.dumps(base_row))
    crit_row["choices"].append({"id": 2, "action_type": "wait", "description": "Wait"})
    crit_row["request"]["question"] = {"type": "choice", "criteria": {"first": "Left", "second": "Wait"}}
    in_crit = tmp_path / "crit.jsonl"
    in_crit.write_text(json.dumps(crit_row) + "\n", encoding="utf-8")
    out_crit = tmp_path / "out_crit"
    assert evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=in_crit,
        output_dir=out_crit,
        skip_helper=True,
        batch_size=1,
        dtype="float32",
        use_fla_kernels=False,
    )["complete"]
    crit_row["request"]["question"]["criteria"] = {"second": "Wait", "first": "Left"}
    in_crit.write_text(json.dumps(crit_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot --resume"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=in_crit,
            output_dir=out_crit,
            skip_helper=True,
            resume=True,
            batch_size=1,
            dtype="float32",
            use_fla_kernels=False,
        )

    # 4) Hard process termination (os._exit) mid-run must resume cleanly without false screenshot mismatch
    in_crash = tmp_path / "crash.jsonl"
    in_crash.write_text(
        "".join(json.dumps(dict(base_row, id=str(i))) + "\n" for i in range(4)),
        encoding="utf-8",
    )
    out_crash = tmp_path / "out_crash"
    crash_args = {
        "model_name_or_path": str(ckpt),
        "input_path": str(in_crash),
        "output_dir": str(out_crash),
        "skip_helper": True,
        "batch_size": 1,
        "dtype": "float32",
        "use_fla_kernels": False,
    }
    crash_script = """
import json, os, sys
from pathlib import Path
from jev_agent.evaluation import android_control_eval as ac
args = json.loads(sys.argv[1])
args["input_path"] = Path(args["input_path"])
args["output_dir"] = Path(args["output_dir"])
orig_prepare = ac._prepare_eval_item
def interrupt(row, **kwargs):
    if str(row["id"]) == "2":
        os._exit(42)
    return orig_prepare(row, **kwargs)
ac._prepare_eval_item = interrupt
ac.evaluate_android_control(**args)
"""
    repo_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    child = subprocess.run([sys.executable, "-c", crash_script, json.dumps(crash_args)], env=env, timeout=120)
    assert child.returncode == 42
    resumed = evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=in_crash,
        output_dir=out_crash,
        skip_helper=True,
        resume=True,
        batch_size=1,
        dtype="float32",
        use_fla_kernels=False,
    )
    assert resumed["complete"] is True
    assert resumed["succeeded"] == 4
    ids = [json.loads(line)["id"] for line in (out_crash / "results.jsonl").read_text().splitlines() if line.strip()]
    assert sorted(ids) == ["0", "1", "2", "3"]


def test_android_control_scores_guard_validation_data_uri_and_helper_failures(tmp_path):
    ckpt = build_tiny_jev_checkpoint(tmp_path / "guard_ckpt", readout_dtype="float32")
    img_path = tmp_path / "ui.png"
    buf = io.BytesIO()
    im = Image.new("RGB", (64, 64), color=(180, 200, 220))
    im.save(img_path)
    im.save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # 1) Existing scores.json alone must not be overwritten
    in_ok = tmp_path / "ok.jsonl"
    in_ok.write_text(
        json.dumps(
            {
                "id": "0",
                "request": {
                    "state": "Test",
                    "question": {"type": "choice", "options": ["left"]},
                    "images": [data_uri, str(img_path.resolve())],
                },
                "choices": [{"id": 1, "action_type": "scroll", "direction": "left", "description": "Left"}],
                "reference": {"action_type": "scroll", "direction": "left"},
                "nodes": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    scores_only_dir = tmp_path / "scores_only"
    scores_only_dir.mkdir()
    (scores_only_dir / "scores.json").write_text('{"retained": true}', encoding="utf-8")
    with pytest.raises(FileExistsError):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=in_ok,
            output_dir=scores_only_dir,
            image_root=tmp_path,
            skip_helper=True,
            dtype="float32",
            use_fla_kernels=False,
        )
    assert json.loads((scores_only_dir / "scores.json").read_text(encoding="utf-8")) == {"retained": True}

    # 2) Inline data URI + in-root absolute path must evaluate AND resume cleanly
    out_uri = tmp_path / "out_uri"
    assert evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=in_ok,
        output_dir=out_uri,
        image_root=tmp_path,
        skip_helper=True,
        dtype="float32",
        use_fla_kernels=False,
    )["complete"]
    assert evaluate_android_control(
        model_name_or_path=str(ckpt),
        input_path=in_ok,
        output_dir=out_uri,
        image_root=tmp_path,
        skip_helper=True,
        resume=True,
        dtype="float32",
        use_fla_kernels=False,
    )["complete"]

    # 3) Option-vs-choices mismatch and missing reference must be rejected upfront with sample ID
    bad_mismatch = tmp_path / "mismatch.jsonl"
    bad_mismatch.write_text(
        json.dumps(
            {
                "id": "bad_count_7",
                "request": {"state": "Test", "question": {"type": "choice", "options": ["left"]}, "images": ["ui.png"]},
                "choices": [
                    {"id": 1, "action_type": "scroll", "direction": "left"},
                    {"id": 2, "action_type": "wait"},
                ],
                "reference": {"action_type": "scroll", "direction": "left"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bad_count_7"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=bad_mismatch,
            output_dir=tmp_path / "out_mismatch",
            skip_helper=True,
            dtype="float32",
            use_fla_kernels=False,
        )

    bad_ref = tmp_path / "bad_ref.jsonl"
    bad_ref.write_text(
        in_ok.read_text(encoding="utf-8")
        + json.dumps(
            {
                "id": "missing_ref_9",
                "request": {"state": "Test", "question": {"type": "choice", "options": ["left"]}, "images": ["ui.png"]},
                "choices": [{"id": 1, "action_type": "scroll", "direction": "left"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing_ref_9"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=bad_ref,
            output_dir=tmp_path / "out_bad_ref",
            skip_helper=True,
            dtype="float32",
            use_fla_kernels=False,
        )

    # 4) Failed helper calls (e.g. unreachable / HTTP error) must still increment helper_calls & helper_failed
    in_helper_fail = tmp_path / "helper_fail.jsonl"
    in_helper_fail.write_text(
        json.dumps(
            {
                "id": "h1",
                "request": {"state": "Type hi", "question": {"type": "choice", "options": ["type"]}, "images": ["ui.png"]},
                "choices": [{"id": 1, "action_type": "input_text", "description": "Type"}],
                "reference": {"action_type": "input_text", "text": "hi"},
                "nodes": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_hfail = tmp_path / "out_hfail"
    with pytest.raises(RuntimeError, match="All AndroidControl samples failed"):
        evaluate_android_control(
            model_name_or_path=str(ckpt),
            input_path=in_helper_fail,
            output_dir=out_hfail,
            skip_helper=False,
            helper_base_url="http://127.0.0.1:1/v1",
            helper_model="unreachable/helper",
            dtype="float32",
            use_fla_kernels=False,
        )
    hfail_scores = json.loads((out_hfail / "scores.json").read_text(encoding="utf-8"))
    assert hfail_scores["groups"]["all"]["helper_calls"] == 1
    assert hfail_scores["groups"]["all"]["helper_failed"] == 1
    assert hfail_scores["groups"]["all"]["helper_succeeded"] == 0


@pytest.mark.parametrize("tail_kind", ["utf8", "newline", "partial_json"])
def test_android_control_interrupted_tail_utf8_and_missing_newline(tmp_path, tail_kind):
    ckpt = build_tiny_jev_checkpoint(tmp_path / "tail_ckpt", readout_dtype="float32")
    Image.new("RGB", (64, 64), "white").save(tmp_path / "ui.png")
    rows = [
        {
            "id": str(i),
            "request": {
                "state": "Test",
                "question": {"type": "choice", "options": ["left"]},
                "images": ["ui.png"],
            },
            "choices": [{"id": 1, "action_type": "scroll", "direction": "left", "description": "Left"}],
            "reference": {"action_type": "scroll", "direction": "left"},
            "nodes": [],
        }
        for i in range(2)
    ]
    in_path = tmp_path / "steps.jsonl"
    in_path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    out_dir = tmp_path / "out"
    common = dict(
        model_name_or_path=str(ckpt),
        input_path=in_path,
        output_dir=out_dir,
        skip_helper=True,
        batch_size=1,
        dtype="float32",
        use_fla_kernels=False,
    )
    assert evaluate_android_control(**common)["succeeded"] == 2
    results_file = out_dir / "results.jsonl"
    first_record_bytes = results_file.read_bytes().split(b"\n")[0]
    tail_suffix = {
        "utf8": b'\n{"id":"1","text":"' + bytes([0xE6, 0xB5]),
        "newline": b"",
        "partial_json": b'\n{"id":"1","text":',
    }[tail_kind]
    results_file.write_bytes(first_record_bytes + tail_suffix)

    resumed = evaluate_android_control(**common, resume=True)
    assert resumed["succeeded"] == 2
    assert [json.loads(x)["id"] for x in results_file.read_text(encoding="utf-8").splitlines()] == ["0", "1"]
