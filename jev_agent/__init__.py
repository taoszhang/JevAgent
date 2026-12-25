"""JevAgent: Decision model inference, evaluation harnesses, and SFT training."""

from .inference.decision_io import (
    DEFAULT_INSTRUCTIONS,
    MAX_OPTIONS,
    SYSTEM_PROMPT,
    answer,
    decision_messages,
    describe,
    normalize_question,
    options,
)
from .inference.modeling_jev import JevDecisionModel, enable_noncausal_full_attention, load_decision_model

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_INSTRUCTIONS",
    "JevDecisionModel",
    "MAX_OPTIONS",
    "SYSTEM_PROMPT",
    "__version__",
    "answer",
    "decision_messages",
    "describe",
    "enable_noncausal_full_attention",
    "load_decision_model",
    "normalize_question",
    "options",
]
