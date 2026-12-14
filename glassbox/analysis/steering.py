"""Feature steering — grab a concept and turn the knob.

This is the most visceral demonstration that SAE features are *causal*, not just
correlational labels. Every SAE feature has a **decoder direction**: the vector
it writes into the residual stream when it fires. If we add that direction in
ourselves — at every position, during generation — we are forcing the concept on
regardless of the prompt. The model starts steering its output toward it.

This is exactly the mechanism behind Anthropic's "Golden Gate Claude" (2024),
where amplifying a single Golden-Gate-Bridge feature made the model bring up the
bridge in almost any conversation. Here we do the small-scale version on GPT-2.

How strength is measured
------------------------
We use the feature's decoder direction normalised to unit length, then add
``strength * unit_direction`` to the residual stream. So ``strength`` is in the
same units as the residual stream's own norm (typically tens for GPT-2 small).
Small values nudge; large values obsess; too large and the text turns to mush —
seeing that whole range is part of the lesson.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformer_lens.hook_points import HookPoint

from glassbox.analysis.sae import SAEBank, _sae_id_for_layer
from glassbox.session import Session


@dataclass
class SteeringResult:
    prompt: str
    layer: int
    feature: int
    strength: float
    baseline_text: str
    steered_text: str


def feature_direction(sae, feature: int) -> torch.Tensor:
    """Unit-length decoder direction for ``feature`` — what it writes when it fires."""
    d = sae.W_dec[feature]
    return d / d.norm()


def _make_steering_hook(direction: torch.Tensor, strength: float):
    def hook(resid: torch.Tensor, hook: HookPoint):
        # resid: [batch, seq, d_model]. Push every position toward the concept.
        return resid + strength * direction.to(resid.dtype)

    return hook


def steer(
    session: Session,
    prompt: str,
    layer: int,
    feature: int,
    *,
    strength: float = 8.0,
    max_new_tokens: int = 30,
    temperature: float = 0.0,
    seed: int | None = 0,
    bank: SAEBank | None = None,
) -> SteeringResult:
    """Generate text with and without amplifying one SAE feature.

    Args:
        layer: Layer whose residual stream we inject into.
        feature: The SAE feature index to amplify (see ``sae.decompose``).
        strength: How hard to push (in residual-norm units). Try 4–16.
        max_new_tokens: How many tokens to generate.
        temperature: ``0.0`` = greedy/deterministic; ``>0`` samples, which reads
            more naturally and avoids the repetition loops a 124M model falls
            into under greedy decoding.
        seed: RNG seed for reproducible sampling (only used when sampling).
        bank: Optional shared :class:`SAEBank`.
    """
    model = session.model
    bank = bank or SAEBank(session)
    sae = bank.get(layer)
    direction = feature_direction(sae, feature)

    do_sample = temperature > 0.0
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, verbose=False)
    if do_sample:
        gen_kwargs["temperature"] = temperature

    def generate() -> str:
        if seed is not None and do_sample:
            torch.manual_seed(seed)
        return model.generate(prompt, **gen_kwargs)

    with torch.no_grad():
        baseline = generate()
        hook = _make_steering_hook(direction, strength)
        with model.hooks(fwd_hooks=[(_sae_id_for_layer(layer), hook)]):
            steered = generate()

    return SteeringResult(
        prompt=prompt,
        layer=layer,
        feature=feature,
        strength=strength,
        baseline_text=baseline,
        steered_text=steered,
    )
