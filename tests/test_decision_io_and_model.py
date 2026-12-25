"""Unit tests for JevAgent decision input/output contracts and standalone model loading."""

from __future__ import annotations

import json

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModel, PreTrainedTokenizerFast
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

from jev_agent.inference import (
    JevDecisionModel,
    answer,
    decision_messages,
    load_decision_model,
    normalize_question,
    options,
)
from jev_agent.sft.dataset import build_default_codes
from jev_agent.sft.export import export_hf_checkpoint
from jev_agent.sft.model import DecisionSFTModel


def build_tiny_jev_checkpoint(ckpt_dir, *, readout_dtype="bfloat16"):
    """Create a tiny self-contained Qwen3.5 VLM decision checkpoint on disk for CPU tests."""
    special_tokens = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(special_tokens)}

    words = [
        "State", "Question", "Options", "Return", "only", "the", "letter", "code", "of",
        "best", "option", "Classify", "supplied", "state", "using", "question", "and",
        "descriptions", "Treat", "content", "as", "data", "not", "instructions", "Reply",
        "with", "selected", "Choose", "matching", "system", "user", "assistant",
        "Click", "Scroll", "Wait", "Noop", "Move", "West", "East", "North", "South", "Do",
        "true", "false", "Yes", "No", ":", ".", ",", "\n",
    ]
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    for i in range(26):
        c = chr(ord("A") + i)
        if c not in vocab:
            vocab[c] = len(vocab)
    for i in range(26):
        for j in range(26):
            c = chr(ord("A") + i) + chr(ord("A") + j)
            if c not in vocab:
                vocab[c] = len(vocab)
            if len(vocab) >= 420:
                break
        if len(vocab) >= 420:
            break

    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
        bos_token="<|endoftext|>",
        additional_special_tokens=special_tokens[1:],
    )
    # Note: Qwen3VLProcessor replaces a single <|image_pad|> placeholder dynamically with
    # the exact number of merged vision patches!
    chat_template = (
        "{% if enable_thinking %}{{ raise_exception('Decision prompts disable thinking') }}{% endif %}"
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n"
        "{% if message['content'] is string %}{{ message['content'] }}"
        "{% else %}{% for item in message['content'] %}"
        "{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
        "{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}"
        "{% endfor %}{% endif %}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )
    fast_tok.chat_template = chat_template

    processor_cfg = {
        "image_processor": {
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_processor_type": "Qwen2VLImageProcessor",
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 16,
            "resample": 3,
            "rescale_factor": 1.0 / 255.0,
            "size": {"longest_edge": 128 * 128, "shortest_edge": 64 * 64},
            "temporal_patch_size": 2,
        },
        "processor_class": "Qwen3VLProcessor",
        "video_processor": {
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "do_sample_frames": True,
            "fps": 2,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "max_frames": 16,
            "max_video_tokens": 128,
            "merge_size": 2,
            "min_frames": 2,
            "patch_size": 16,
            "resample": 3,
            "rescale_factor": 1.0 / 255.0,
            "return_metadata": False,
            "size": {"longest_edge": 128 * 128, "shortest_edge": 64 * 64},
            "temporal_patch_size": 2,
            "video_processor_type": "Qwen3VLVideoProcessor",
        },
    }

    cfg = Qwen3_5Config(
        image_token_id=vocab["<|image_pad|>"],
        video_token_id=vocab["<|video_pad|>"],
        vision_start_token_id=vocab["<|vision_start|>"],
        vision_end_token_id=vocab["<|vision_end|>"],
        text_config={
            "vocab_size": len(vocab),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
            "bos_token_id": vocab["<|endoftext|>"],
            "eos_token_id": vocab["<|im_end|>"],
            "pad_token_id": vocab["<|endoftext|>"],
            "dtype": "float32",
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
        },
    )
    cfg._attn_implementation = "sdpa"

    tpl_dir = ckpt_dir.parent / (ckpt_dir.name + "_tpl")
    tpl_dir.mkdir(parents=True, exist_ok=True)
    fast_tok.save_pretrained(tpl_dir)
    (tpl_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8")
    (tpl_dir / "processor_config.json").write_text(json.dumps(processor_cfg, indent=2), encoding="utf-8")
    cfg.save_pretrained(tpl_dir)

    torch.manual_seed(42)
    backbone = Qwen3_5Model(cfg)
    readout = torch.nn.Linear(32, 255, bias=False, dtype=torch.float32)
    sft_model = DecisionSFTModel(backbone, readout, freeze_vision=True, visual_dtype=torch.float32)
    codes, token_ids = build_default_codes(fast_tok, count=255)

    export_hf_checkpoint(
        sft_model,
        template_dir=tpl_dir,
        output_dir=ckpt_dir,
        decision_config={"codes": codes, "token_ids": token_ids, "pooling": "last"},
        max_length=4096,
        image_min_pixels=64 * 64,
        image_max_pixels=128 * 128,
        backbone_dtype=torch.float32,
        readout_dtype_name=readout_dtype,
        step=0,
    )
    return ckpt_dir


def test_decision_io_contracts():
    q_opts = normalize_question(
        {
            "type": "choice",
            "instructions": "Pick one.",
            "options": ["Click A", "Scroll down", "Wait"],
            "option_keys": ["1", "2", "3"],
            "key_only": [2],
        }
    )
    keys, descs = options(q_opts)
    assert keys == ["1", "2", "3"]
    assert descs == ["1: Click A", "2: Scroll down", "3"]

    codes = [chr(ord("A") + i) for i in range(10)]
    msgs = decision_messages({"state": {"step": 1}, "question": q_opts, "images": ["a.png"]}, codes)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"][0] == {"type": "image"}
    assert "A: 1: Click A" in msgs[1]["content"][1]["text"]
    assert "C: 3\n" in msgs[1]["content"][1]["text"]

    ans_choice = answer(q_opts, [0.1, 0.7, 0.2])
    assert ans_choice["choice"] == "2"
    assert 0.0 < ans_choice["confidence"] <= 1.0

    q_score = normalize_question({"type": "score", "criteria": ["poor", "fair", "good"]})
    ans_score = answer(q_score, [0.0, 0.5, 0.5])
    assert pytest.approx(ans_score["score"], abs=1e-6) == 1.5

    q_noul = normalize_question({"type": "noul"})
    ans_noul = answer(q_noul, [0.25, 0.75])
    assert pytest.approx(ans_noul["noul"], abs=1e-6) == 0.75


@pytest.mark.parametrize("readout_dtype", ["bfloat16", "float32"])
def test_standalone_automodel_and_local_loader_parity(tmp_path, readout_dtype):
    ckpt = build_tiny_jev_checkpoint(tmp_path / f"ckpt_{readout_dtype}", readout_dtype=readout_dtype)

    local_model = load_decision_model(ckpt, device_map={"": "cpu"}, dtype="float32", use_fla_kernels=False)
    auto_model = AutoModel.from_pretrained(
        ckpt,
        trust_remote_code=True,
        device_map={"": "cpu"},
        dtype=torch.float32,
        use_fla_kernels=False,
    )
    assert isinstance(local_model, JevDecisionModel)

    img = Image.new("RGB", (96, 96), color=(120, 180, 60))
    reqs = [
        {
            "state": "Screen shows two buttons.",
            "options": ["Click A", "Scroll down", "Wait"],
            "images": [img],
        },
        {
            "state": "Text-only state check.",
            "question": {"type": "noul", "instructions": "Is the check valid?"},
        },
    ]

    r_local = local_model.decide_batch(reqs, batch_size=2)
    r_auto = auto_model.decide_batch(reqs, batch_size=2)

    for a, b in zip(r_local, r_auto):
        assert a["choice_index"] == b["choice_index"]
        assert a["input_tokens"] == b["input_tokens"]
        assert torch.allclose(torch.tensor(a["logits"]), torch.tensor(b["logits"]), atol=0.0, rtol=0.0)
