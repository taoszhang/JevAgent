"""Optional CUDA Flash-Linear-Attention (FLA) causal_conv1d kernel installation for Qwen3.5 SFT."""

from __future__ import annotations

import os
from typing import Any


def install_training_convolution(device_type: str, backend: str | None = None) -> dict[str, Any]:
    """Configure Qwen3.5 ``causal_conv1d_fn`` for training.

    On CUDA, uses FLA's Triton kernel with unfused BF16 activation (matching reference
    BF16 rounding before SiLU) when ``flash-linear-attention`` is installed.
    Set ``JEV_CUDA_CONV_BACKEND=reference`` (or ``backend='reference'``) to force the
    pure-PyTorch Transformers implementation.
    """
    requested = backend or os.environ.get("JEV_CUDA_CONV_BACKEND", "auto")
    if requested not in ("auto", "fla", "reference"):
        raise ValueError(f"Unsupported JEV_CUDA_CONV_BACKEND: {requested!r}")

    from transformers.activations import ACT2FN
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
    import torch.nn.functional as F

    if not hasattr(modeling, "_jev_original_sft_kernels"):
        modeling._jev_original_sft_kernels = {
            name: getattr(modeling, name)
            for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
        }
    orig = modeling._jev_original_sft_kernels
    orig_conv = orig["causal_conv1d_fn"]

    def _cpu_safe_chunk(query, *args, **kwargs):
        if not query.is_cuda:
            return getattr(orig["torch_chunk_gated_delta_rule"], "__wrapped__", orig["torch_chunk_gated_delta_rule"])(
                query, *args, **kwargs
            )
        return orig["torch_chunk_gated_delta_rule"](query, *args, **kwargs)

    def _cpu_safe_recurrent(query, *args, **kwargs):
        if not query.is_cuda:
            return getattr(
                orig["torch_recurrent_gated_delta_rule"], "__wrapped__", orig["torch_recurrent_gated_delta_rule"]
            )(query, *args, **kwargs)
        return orig["torch_recurrent_gated_delta_rule"](query, *args, **kwargs)

    modeling.torch_chunk_gated_delta_rule = _cpu_safe_chunk
    modeling.torch_recurrent_gated_delta_rule = _cpu_safe_recurrent

    def _cpu_safe_reference_conv(x, weight, bias=None, activation=None, **kwargs):
        if not x.is_cuda:
            _, hidden_size, seq_len = x.shape
            out = F.conv1d(
                x.to(weight.dtype),
                weight=weight.unsqueeze(1),
                bias=bias,
                padding=weight.shape[-1] - 1,
                groups=hidden_size,
            )[:, :, :seq_len]
            if activation is not None:
                out = ACT2FN[activation](out)
            return out.to(x.dtype)
        return orig_conv(x, weight, bias=bias, activation=activation, **kwargs)

    if device_type != "cuda" or requested == "reference":
        modeling.causal_conv1d_fn = _cpu_safe_reference_conv
        return {
            "device": device_type,
            "causal_conv1d_backend": "reference",
            "implementation": "transformers_default",
        }

    try:
        from fla.modules.convolution import causal_conv1d
    except ImportError:
        if requested == "fla":
            raise
        modeling.causal_conv1d_fn = _cpu_safe_reference_conv
        return {
            "device": device_type,
            "causal_conv1d_backend": "reference",
            "implementation": "transformers_default_fallback",
        }

    def _accelerated_conv(x, weight, bias=None, activation=None, **kwargs):
        if not x.is_cuda:
            return _cpu_safe_reference_conv(x, weight, bias=bias, activation=activation, **kwargs)
        # Round convolution output to BF16 before SiLU activation, matching reference numerics.
        output, _ = causal_conv1d(
            x.transpose(1, 2).contiguous(),
            weight,
            bias=bias,
            activation=None,
            backend="triton",
        )
        output = output.transpose(1, 2)
        if activation is not None:
            output = ACT2FN[activation](output)
        return output

    modeling.causal_conv1d_fn = _accelerated_conv
    return {
        "device": device_type,
        "causal_conv1d_backend": "fla",
        "implementation": "fla_triton_unfused_activation",
    }
