"""Model layer — loading transformer LMs and reading their internals."""

from glassbox.model.loader import (
    SUPPORTED_MODELS,
    get_device,
    load_model,
    model_summary,
)
from glassbox.model.attention import (
    AttentionResult,
    extract_attention,
    head_metrics,
)

__all__ = [
    "SUPPORTED_MODELS",
    "get_device",
    "load_model",
    "model_summary",
    "AttentionResult",
    "extract_attention",
    "head_metrics",
]
