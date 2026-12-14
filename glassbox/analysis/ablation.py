"""Ablation — lesion a component and watch the model change.

Activation patching answers "does this component carry the *difference* between
two prompts?" Ablation asks the blunter question: "what happens to the model's
output if this component simply isn't there?" You knock a head (or an MLP
neuron) out and see how the prediction degrades. It's the interpretability
equivalent of a lesion study in neuroscience.

Two ways to "remove" a component
--------------------------------
* **Zero ablation** — set its output to zero. Simple, but a bit unfair: zero is
  often off-distribution (the model never sees a head output exactly nothing),
  so it can over-state importance.
* **Mean ablation** — replace its output with its *average* output over some
  baseline text. This removes the component's *information* while keeping
  activations on-distribution, and is what serious circuit work uses.

We support both; mean ablation needs a baseline corpus to average over.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformer_lens.hook_points import HookPoint

from glassbox.analysis.components import head as head_component
from glassbox.analysis.components import validate
from glassbox.session import Session


@dataclass
class AblationResult:
    """Effect of removing one or more components on the next-token prediction.

    Attributes:
        baseline_top: ``(token, prob)`` pairs before ablation.
        ablated_top: ``(token, prob)`` pairs after ablation.
        logit_diff_before / logit_diff_after: If a correct/wrong pair was given,
            the behaviour metric before and after — the headline numbers.
    """

    components: list[tuple[int, int]]
    mode: str
    baseline_top: list[tuple[str, float]]
    ablated_top: list[tuple[str, float]]
    logit_diff_before: float | None = None
    logit_diff_after: float | None = None

    @property
    def logit_diff_drop(self) -> float | None:
        if self.logit_diff_before is None:
            return None
        return self.logit_diff_before - self.logit_diff_after


def _head_mean_over_baseline(
    session: Session, layer: int, baseline_prompts: list[str]
) -> torch.Tensor:
    """Average ``z`` output per head over a baseline corpus. Shape ``[n_heads, d_head]``."""
    totals = None
    count = 0
    for prompt in baseline_prompts:
        _, cache = session.run_with_cache(prompt, use_cache=False)
        z = cache["z", layer][0]  # [seq, n_heads, d_head]
        s = z.sum(dim=0)
        totals = s if totals is None else totals + s
        count += z.shape[0]
    return totals / count


# A tiny neutral baseline corpus for mean ablation. Short on purpose (8 GB).
DEFAULT_BASELINE = [
    "The weather today is quite pleasant and mild.",
    "She walked into the room and sat down quietly.",
    "Scientists published their findings in the journal last week.",
    "He poured a cup of coffee and read the newspaper.",
]


def ablate_heads(
    session: Session,
    prompt: str,
    heads: list[tuple[int, int]],
    *,
    mode: str = "mean",
    correct: str | None = None,
    wrong: str | None = None,
    top_k: int = 5,
    baseline_prompts: list[str] | None = None,
    max_prompt_tokens: int | None = None,
) -> AblationResult:
    """Remove the given attention heads and report the effect on the prediction.

    Args:
        heads: List of ``(layer, head)`` pairs to lesion.
        mode: ``"mean"`` (default, on-distribution) or ``"zero"``.
        correct / wrong: Optional answer pair to also report the logit-diff drop.
        baseline_prompts: Corpus to average over for mean ablation.
        max_prompt_tokens: Optional interactive input limit, including the start token.
    """
    model = session.model
    validate(model.cfg, [head_component(layer, index) for layer, index in heads])
    tokens = model.to_tokens(prompt)
    if max_prompt_tokens is not None and tokens.shape[1] > max_prompt_tokens:
        raise ValueError(f"This tool accepts up to {max_prompt_tokens} prompt tokens, including the start token.")

    # Precompute the mean output per (layer, head) we intend to ablate.
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    means: dict[int, torch.Tensor] = {}
    if mode == "mean":
        baseline = baseline_prompts or DEFAULT_BASELINE
        for layer in by_layer:
            means[layer] = _head_mean_over_baseline(session, layer, baseline)
    elif mode != "zero":
        raise ValueError(f"mode must be 'mean' or 'zero', got {mode!r}")

    def make_hook(layer: int, layer_heads: list[int]):
        def hook(activation: torch.Tensor, hook: HookPoint):
            # activation: [batch, seq, n_heads, d_head]
            for head in layer_heads:
                if mode == "zero":
                    activation[:, :, head, :] = 0.0
                else:
                    activation[:, :, head, :] = means[layer][head]
            return activation

        return hook

    fwd_hooks = [
        (f"blocks.{layer}.attn.hook_z", make_hook(layer, lh))
        for layer, lh in by_layer.items()
    ]

    with torch.no_grad():
        base_logits = model(tokens)
        abl_logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

    def topk(logits):
        probs = logits[0, -1].softmax(-1)
        t = probs.topk(top_k)
        return [(session.str_token(int(i)), float(p)) for p, i in zip(t.values, t.indices)]

    ld_before = ld_after = None
    if correct is not None and wrong is not None:
        c, w = session.to_single_token(correct), session.to_single_token(wrong)
        ld_before = float(base_logits[0, -1, c] - base_logits[0, -1, w])
        ld_after = float(abl_logits[0, -1, c] - abl_logits[0, -1, w])

    return AblationResult(
        components=heads,
        mode=mode,
        baseline_top=topk(base_logits),
        ablated_top=topk(abl_logits),
        logit_diff_before=ld_before,
        logit_diff_after=ld_after,
    )
