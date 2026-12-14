"""Model loading — Layer 1 of the Glass Box architecture.

This module loads small open-source transformer language models and wraps them
with TransformerLens' ``HookedTransformer``. The hooked wrapper is what makes
the rest of the project possible: it exposes named hook points at every layer
so we can *read* activations (attention, MLP, residual stream) and later
*intervene* on them (ablation, activation patching).
"""

from __future__ import annotations

import torch
from transformer_lens import HookedTransformer

# Friendly name -> the identifier TransformerLens / HuggingFace expects.
# Note: "gpt2" in TransformerLens means GPT-2 *small* (124M parameters).
SUPPORTED_MODELS: dict[str, str] = {
    "gpt2-small": "gpt2",
    "pythia-160m": "pythia-160m",
}


def get_device(prefer: str | None = None) -> str:
    """Return the best available torch device as a string.

    Order of preference: an explicit choice, then CUDA (NVIDIA GPU), then MPS
    (Apple Silicon), then CPU. GPT-2 small runs fine on CPU for single prompts,
    so a missing GPU is not a blocker for early development.
    """
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str = "gpt2-small", device: str | None = None) -> HookedTransformer:
    """Load a supported model as a ``HookedTransformer`` in evaluation mode.

    Args:
        name: A key of ``SUPPORTED_MODELS`` (e.g. ``"gpt2-small"``).
        device: Optional explicit device; auto-detected when omitted.

    Returns:
        A ``HookedTransformer`` ready for ``run_with_cache`` and hook-based work.
    """
    if name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model {name!r}. Supported: {', '.join(SUPPORTED_MODELS)}"
        )
    device = get_device(device)
    model = HookedTransformer.from_pretrained(SUPPORTED_MODELS[name], device=device)
    model.eval()  # disable dropout — interpretability needs deterministic runs
    return model


def model_summary(model: HookedTransformer) -> dict:
    """Return a small dict describing the model's architecture.

    Handy for sanity-checking that the right model loaded and for printing in
    the demo scripts.
    """
    cfg = model.cfg
    return {
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_model": cfg.d_model,
        "d_head": cfg.d_head,
        "d_mlp": cfg.d_mlp,
        "n_ctx": cfg.n_ctx,
        "d_vocab": cfg.d_vocab,
        "n_params": sum(p.numel() for p in model.parameters()),
        "device": str(cfg.device),
    }
