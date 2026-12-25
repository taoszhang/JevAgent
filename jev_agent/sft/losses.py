"""Categorical decision cross-entropy and Brier score supervision losses."""

from __future__ import annotations

import torch


def categorical_losses(
    logp: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute categorical cross-entropy and Brier score over valid candidate slots.

    Supports both one-hot integer supervision and soft probability distributions.
    """
    ce = -(target * logp).sum(dim=-1)
    brier = (logp.exp() - target).square().sum(dim=-1)
    if weights is None:
        return ce.mean(), brier.mean()
    if weights.shape != ce.shape:
        raise ValueError("Expected one scalar weight per supervised decision.")
    denom = weights.sum().clamp_min(1e-12)
    return (ce * weights).sum() / denom, (brier * weights).sum() / denom
