"""Representative benchmark evaluation runners for Crafter (BALROG) and AndroidControl."""

from .android_control_metrics import (
    match_same_type,
    reference_target,
    score_mobilerl,
    score_step,
    summarize_android_control,
    text_f1,
)


def __getattr__(name):
    if name in {"evaluate_crafter", "run_crafter_episode"}:
        from . import crafter_eval

        return getattr(crafter_eval, name)
    raise AttributeError(name)


__all__ = [
    "evaluate_crafter",
    "match_same_type",
    "reference_target",
    "run_crafter_episode",
    "score_mobilerl",
    "score_step",
    "summarize_android_control",
    "text_f1",
]
