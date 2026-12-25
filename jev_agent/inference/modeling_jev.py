"""Standalone, single-forward-pass inference for Jev decision checkpoints."""

import base64
import io
import json
import math
import os
import warnings
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoProcessor, PreTrainedModel
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

from .decision_io import MAX_OPTIONS, answer, decision_messages, normalize_question, options


def open_image(value, image_root=None):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, str) and value.startswith("data:image/"):
        value = io.BytesIO(base64.b64decode(value.split(",", 1)[1], validate=True))
    elif isinstance(value, (str, os.PathLike)) and image_root is not None:
        root = Path(image_root).resolve()
        value = (root / value).resolve()
        if not value.is_relative_to(root):
            raise ValueError("Image path is outside the configured image root.")
    with Image.open(value) as image:
        return image.convert("RGB")


def enable_noncausal_full_attention(text_model):
    """Use bidirectional full-attention layers; preserve padding and recurrence."""
    if text_model.config._attn_implementation != "sdpa":
        raise ValueError("Noncausal full attention requires SDPA.")

    def mask_inputs(module, args, kwargs):
        if args or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
            raise ValueError("Use keyword inputs without a KV cache.")
        embeddings = kwargs.get("inputs_embeds")
        if embeddings is None:
            embeddings = module.embed_tokens(kwargs["input_ids"])
        padding = kwargs.get("attention_mask")
        if padding is None:
            padding = torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.bool)
        if not isinstance(padding, torch.Tensor) or padding.ndim != 2 or padding.shape != embeddings.shape[:2]:
            raise ValueError("Expected a 2D padding mask matching the input.")
        if not padding.bool().any(dim=-1).all():
            raise ValueError("Every input must contain at least one unmasked token.")
        kwargs["attention_mask"] = {
            "full_attention": padding[:, None, None, :].bool(),
            "linear_attention": create_recurrent_attention_mask(
                config=module.config, inputs_embeds=embeddings, attention_mask=padding,
            ),
        }
        return args, kwargs

    text_model.register_forward_pre_hook(mask_inputs, with_kwargs=True)


def _torch_causal_conv1d(hidden_states, weight, bias=None, activation=None):
    import torch.nn.functional as F
    from transformers.activations import ACT2FN

    _, hidden_size, seq_len = hidden_states.shape
    padding = weight.shape[-1] - 1
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def _install_qwen35_conv_and_fla(*, use_fla: bool) -> bool:
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if not hasattr(modeling_qwen3_5, "_jev_orig_kernels"):
        modeling_qwen3_5._jev_orig_kernels = {
            name: getattr(modeling_qwen3_5, name)
            for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
        }
    orig = modeling_qwen3_5._jev_orig_kernels

    fla_conv = None
    fla_chunk = None
    if use_fla and torch.cuda.is_available():
        try:
            from fla.modules.convolution import causal_conv1d
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            fla_conv = causal_conv1d
            fla_chunk = chunk_gated_delta_rule
        except ImportError:
            warnings.warn("FLA is unavailable; using the Transformers linear-attention implementation.", stacklevel=2)

    def _dispatch_conv(x, weight, bias=None, activation=None, **kwargs):
        if not x.is_cuda:
            return getattr(orig["causal_conv1d_fn"], "__wrapped__", _torch_causal_conv1d)(
                x, weight, bias=bias, activation=activation, **kwargs
            )
        if fla_conv is not None:
            out, _ = fla_conv(x.transpose(1, 2).contiguous(), weight, bias=bias, activation=activation)
            return out.transpose(1, 2)
        return orig["causal_conv1d_fn"](x, weight, bias=bias, activation=activation, **kwargs)

    def _dispatch_chunk(query, *args, **kwargs):
        if not query.is_cuda:
            return getattr(orig["torch_chunk_gated_delta_rule"], "__wrapped__", orig["torch_chunk_gated_delta_rule"])(
                query, *args, **kwargs
            )
        target = fla_chunk if fla_chunk is not None else orig["torch_chunk_gated_delta_rule"]
        return target(query, *args, **kwargs)

    def _dispatch_recurrent(query, *args, **kwargs):
        if not query.is_cuda:
            return getattr(
                orig["torch_recurrent_gated_delta_rule"], "__wrapped__", orig["torch_recurrent_gated_delta_rule"]
            )(query, *args, **kwargs)
        return orig["torch_recurrent_gated_delta_rule"](query, *args, **kwargs)

    modeling_qwen3_5.causal_conv1d_fn = _dispatch_conv
    modeling_qwen3_5.torch_chunk_gated_delta_rule = _dispatch_chunk
    modeling_qwen3_5.torch_recurrent_gated_delta_rule = _dispatch_recurrent
    return fla_conv is not None


class PrecisionReadout(torch.nn.Linear):
    def forward(self, hidden):
        return super().forward(hidden.to(device=self.weight.device, dtype=self.weight.dtype))


def _checkpoint_directory(name_or_path, hub):
    path = Path(name_or_path).expanduser()
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    # One resolved revision for configuration, tokenizer and all weight files.
    return Path(snapshot_download(
        repo_id=str(name_or_path),
        allow_patterns=["*.json", "*.jinja", "model-*.safetensors", "model.safetensors", "readout.safetensors"],
        **hub,
    ))


class JevDecisionModel(PreTrainedModel):
    config_class = Qwen3_5Config
    base_model_prefix = "backbone"
    main_input_name = "input_ids"
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.backbone = None
        self.readout = None
        self.processor = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, config=None, **kwargs):
        if args:
            raise TypeError("Unexpected positional loader arguments.")
        hub = {k: kwargs.pop(k) for k in ("revision", "cache_dir", "token", "local_files_only", "force_download") if k in kwargs}
        # AutoModel supplies the resolved commit; keep auxiliary downloads on it.
        resolved_commit = kwargs.pop("_commit_hash", None)
        resolved_commit = resolved_commit or getattr(config, "_commit_hash", None)
        if resolved_commit:
            hub["revision"] = resolved_commit
        for key in ("trust_remote_code", "_from_auto", "_from_pipeline", "code_revision"):
            kwargs.pop(key, None)
        adapter_kwargs = kwargs.pop("adapter_kwargs", None)
        if adapter_kwargs and set(adapter_kwargs) - {"token"}:
            raise ValueError("This loader expects a complete checkpoint, not an adapter.")
        loading_info = kwargs.pop("output_loading_info", False)
        use_fla = kwargs.pop("use_fla_kernels", True)
        attn = kwargs.pop("attn_implementation", "sdpa")
        if attn != "sdpa":
            raise ValueError("This checkpoint requires attn_implementation='sdpa'.")
        dtype = kwargs.pop("dtype", kwargs.pop("torch_dtype", torch.bfloat16))
        if dtype is None or dtype == "auto":
            dtype = torch.bfloat16
        elif isinstance(dtype, str):
            if dtype not in ("bfloat16", "float16", "float32"):
                raise ValueError("dtype must be bfloat16, float16 or float32.")
            dtype = getattr(torch, dtype)
        device_map = kwargs.pop("device_map", None)
        max_memory = kwargs.pop("max_memory", None)
        kwargs.pop("low_cpu_mem_usage", None)
        if kwargs:
            raise TypeError(f"Unsupported loader arguments: {sorted(kwargs)}")
        path = _checkpoint_directory(pretrained_model_name_or_path, hub)
        saved_config = cls.config_class.from_pretrained(path, local_files_only=True)
        if config is not None:
            # Do not silently accept an incompatible architecture from the caller.
            for key in ("text_config", "vision_config"):
                if getattr(config, key).to_dict() != getattr(saved_config, key).to_dict():
                    raise ValueError(f"Supplied {key} differs from the saved checkpoint.")
        config = saved_config
        dc = json.loads((path / "decision_config.json").read_text())
        if dc.get("format_version") != 1 or dc.get("prompt_format") != "autojev":
            raise ValueError("Unsupported decision configuration or prompt format.")
        attention_mode = dc.get("attention_mode", "noncausal_full_attention")
        if dc.get("pooling") not in ("last", "mean") or attention_mode != "noncausal_full_attention":
            raise ValueError("Unsupported pooling or attention mode.")
        temperature = float(dc["temperature"])
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Saved temperature must be positive and finite.")
        if dc.get("readout_dtype") not in ("bfloat16", "float32"):
            raise ValueError("Missing or unsupported readout_dtype.")
        limit = dc.get("max_length")
        if type(limit) is not int or limit < 1:
            raise ValueError("max_length must be a positive integer.")
        minimum, maximum = dc["image_min_pixels"], dc["image_max_pixels"]
        if not 0 < minimum <= maximum:
            raise ValueError("Invalid image pixel limits.")
        processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        processor.tokenizer.padding_side = "left"
        codes, token_ids = dc["codes"], dc["token_ids"]
        if len(codes) != MAX_OPTIONS or len(set(codes)) != MAX_OPTIONS or len(token_ids) != MAX_OPTIONS or len(set(token_ids)) != MAX_OPTIONS:
            raise ValueError("Checkpoint requires 255 unique answer codes and token IDs.")
        if [processor.tokenizer.encode(c, add_special_tokens=False) for c in codes] != [[i] for i in token_ids]:
            raise ValueError("Checkpoint answer codes do not match its tokenizer.")
        processor.image_processor.size = {"shortest_edge": minimum, "longest_edge": maximum}
        if torch.cuda.is_available():
            torch.backends.cuda.enable_cudnn_sdp(False)
        _install_qwen35_conv_and_fla(use_fla=bool(use_fla))
        load_args = dict(config=config, dtype=dtype, attn_implementation="sdpa", local_files_only=True,
                         use_safetensors=True, output_loading_info=True)
        if device_map is not None:
            load_args["device_map"] = device_map
        if max_memory is not None:
            load_args["max_memory"] = max_memory
        backbone, info = Qwen3_5Model.from_pretrained(path, **load_args)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Backbone checkpoint did not load exactly: {info}")
        enable_noncausal_full_attention(backbone.language_model)
        readout = PrecisionReadout(config.text_config.hidden_size, MAX_OPTIONS, bias=False,
                                   dtype=getattr(torch, dc["readout_dtype"]))
        weights = load_file(str(path / "readout.safetensors"))
        if set(weights) != {"weight"} or not torch.isfinite(weights["weight"]).all():
            raise ValueError("Decision head must contain only finite weight values.")
        readout.load_state_dict(weights, strict=True)
        readout.to(next(backbone.language_model.norm.parameters()).device)
        model = cls(config)
        model.backbone, model.readout, model.processor = backbone, readout, processor
        model.codes, model.token_ids = codes, token_ids
        model.temperature, model.max_length = temperature, limit
        model.pooling = dc["pooling"]
        model.decision_config = dc
        model.requires_grad_(False)
        model.eval()
        return (model, info) if loading_info else model

    def _require_loaded(self):
        if self.backbone is None or self.readout is None or self.processor is None:
            raise RuntimeError("Load the model using from_pretrained first.")

    def get_input_embeddings(self):
        self._require_loaded()
        return self.backbone.get_input_embeddings()

    @property
    def input_device(self):
        return self.get_input_embeddings().weight.device

    def build_messages(self, *, state, question=None, options=None, instructions=None, option_keys=None, images=None):
        if question is not None and any(x is not None for x in (options, instructions, option_keys)):
            raise ValueError("Use question or options/instructions/option_keys, not both.")
        if question is None:
            question = {"type": "choice", "options": options, "instructions": instructions}
            if option_keys is not None:
                question["option_keys"] = option_keys
        return decision_messages({"state": state, "question": question, "images": images or []}, self.codes)

    def forward(self, **model_inputs):
        """Raw logits [batch, 255]; calibrated decisions use decide/decide_batch."""
        self._require_loaded()
        model_inputs = dict(model_inputs)
        model_inputs["use_cache"] = False
        model_inputs["return_dict"] = True
        padding = model_inputs.get("attention_mask")
        if padding is not None and (padding.ndim != 2 or not padding.bool().any(dim=-1).all()):
            raise ValueError("Expected nonempty inputs and a 2D padding mask.")
        hidden = self.backbone(**model_inputs).last_hidden_state
        if padding is None:
            padding = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        else:
            padding = padding.to(hidden.device).bool()
        if self.pooling == "mean":
            pooled = (hidden.float().masked_fill(~padding.unsqueeze(-1), 0).sum(dim=1)
                      / padding.sum(dim=1, keepdim=True)).to(hidden.dtype)
        else:
            # Also handles right-padded inputs supplied to the low-level API.
            indices = torch.arange(hidden.shape[1], device=hidden.device).expand_as(padding)
            last = indices.masked_fill(~padding, -1).max(dim=1).values
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        return self.readout(pooled).float()

    @torch.inference_mode()
    def decide_batch(self, requests, *, batch_size=8, max_length=None, temperature=None, image_root=None):
        self._require_loaded()
        if not requests:
            return []
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        limit = self.max_length if max_length is None else max_length
        if type(limit) is not int or limit < 1:
            raise ValueError("max_length must be a positive integer.")
        scale = self.temperature if temperature is None else float(temperature)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("temperature must be positive and finite.")
        results = []
        for start in range(0, len(requests), batch_size):
            texts, images, questions = [], [], []
            for row in requests[start:start + batch_size]:
                if "question" in row:
                    if any(k in row for k in ("options", "instructions", "option_keys")):
                        raise ValueError("Ambiguous question and shortcut fields.")
                    q = row["question"]
                else:
                    q = {"type": "choice", "options": row.get("options"), "instructions": row.get("instructions")}
                    if "option_keys" in row:
                        q["option_keys"] = row["option_keys"]
                q = normalize_question(q)
                row_images = row.get("images") or []
                messages = decision_messages({"state": row["state"], "question": q, "images": row_images}, self.codes)
                texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
                loaded = [open_image(im, image_root) for im in row_images]
                images.extend(loaded)
                questions.append(q)
            try:
                encoded = self.processor(text=texts, images=images or None, padding=True, return_tensors="pt")
            finally:
                for im in images:
                    im.close()
            length = int(encoded["input_ids"].shape[1])
            if length > limit:
                raise ValueError(f"Input length {length} exceeds max_length {limit}; no truncation applied.")
            raw = self(**{k: v.to(self.input_device) for k, v in encoded.items()})
            for i, q in enumerate(questions):
                keys, _ = options(q)
                logits = raw[i, :len(keys)]
                if not torch.isfinite(logits).all():
                    raise RuntimeError("Nonfinite decision logits.")
                probs = (logits / scale).softmax(-1).cpu().tolist()
                result = answer(q, probs)
                result.update(probability_values=probs, option_keys=keys, logits=logits.cpu().tolist(),
                              choice_index=max(range(len(probs)), key=probs.__getitem__),
                              input_tokens=int(encoded["attention_mask"][i].sum()))
                results.append(result)
        return results

    def decide(self, *, state, question=None, options=None, instructions=None, option_keys=None,
               images=None, max_length=None, temperature=None, image_root=None):
        if question is not None and any(x is not None for x in (options, instructions, option_keys)):
            raise ValueError("Use question or shortcut fields, not both.")
        row = {"state": state, "images": images or []}
        if question is not None:
            row["question"] = question
        else:
            row.update(options=options, instructions=instructions)
            if option_keys is not None:
                row["option_keys"] = option_keys
        return self.decide_batch([row], batch_size=1, max_length=max_length,
                                 temperature=temperature, image_root=image_root)[0]


def load_decision_model(model_name_or_path, *, device_map=None, dtype="auto", use_fla_kernels=True, **kwargs):
    """Load any local or Hugging Face JevAgent checkpoint with unified decision semantics."""
    if device_map is None and torch.cuda.is_available():
        device_map = {"": "cuda:0"}
    if dtype == "auto":
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return JevDecisionModel.from_pretrained(
        model_name_or_path,
        device_map=device_map,
        dtype=dtype,
        use_fla_kernels=use_fla_kernels,
        **kwargs,
    )
