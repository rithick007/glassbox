"""Attribution patching — discover a circuit in one backward pass.

The cost problem
----------------
Exact activation patching (``patching.py``) re-runs the model once per component.
That's fine for 144 heads, but a full *edge*-level circuit search has thousands
of components and quickly becomes hours of compute — too slow to feel
interactive, and too slow for a laptop.

The gradient trick (Nanda 2023; Syed et al. 2023, "Attribution Patching")
-------------------------------------------------------------------------
Patching a component changes the metric ``M``. A first-order Taylor expansion
estimates that change *without* re-running the model:

    ΔM  ≈  (a_clean − a_corrupt) · ∂M/∂a

We already get ``a_clean`` and ``a_corrupt`` from two forward passes, and a
single backward pass gives ``∂M/∂a`` for **every** activation at once. So the
whole component sweep costs one extra backward pass instead of N forward passes —
the speed-up that makes circuit discovery interactive.

It is an *approximation* (it assumes the patch is small), so we treat its scores
as a fast ranking and confirm the winners with exact patching. The demo shows
the two agree closely on IOI — which is exactly how this method is meant to be
used: attribution to triage, exact patching to confirm.

Where the first-order version breaks, and the fix
-------------------------------------------------
The Taylor expansion is only accurate when the patch is small, and a
clean→corrupt patch is not small. The gradient is evaluated at a single point
(the clean activation), so a component whose effect saturates — which describes
most attention heads, sitting after a softmax — gets a score that reflects the
local slope rather than the actual change. Hanna et al. (2024) show this
systematically mis-ranks components.

**Integrated gradients (EAP-IG)** fixes it by averaging the gradient along the
straight path from the corrupt activation to the clean one:

    ΔM  ≈  (a_clean − a_corrupt) · (1/m) Σ_k  ∂M/∂a │_{a = a_corrupt + (k/m)(a_clean − a_corrupt)}

That costs ``m`` forward+backward passes instead of one, which is still far
cheaper than the ``n_components`` forward passes an exact sweep needs, and it
is the default here for that reason.
"""

from __future__ import annotations

import torch

from glassbox.analysis.components import Component, hook_name, mlp
from glassbox.analysis.determinism import check_gradient_determinism
from glassbox.analysis.components import head as head_component
from glassbox.analysis.patching import PatchingResult, patching_gap
from glassbox.session import Session


def _logit_diff_tensor(logits: torch.Tensor, c: int, w: int) -> torch.Tensor:
    """Differentiable logit difference at the final position (keeps the graph)."""
    return logits[0, -1, c] - logits[0, -1, w]


def attribution_patching_heads(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
) -> PatchingResult:
    """Approximate every head's patching effect with one forward + one backward pass.

    Returns a :class:`PatchingResult` (``kind="head_attribution"``) whose scores
    estimate how much each head's output supports the clean answer. Positive =
    moving the head from its corrupt to its clean value raises the metric, i.e.
    the head contributes to the correct behaviour.
    """
    check_gradient_determinism(session)
    model = session.model
    clean_tokens = model.to_tokens(clean_prompt)
    corrupt_tokens = model.to_tokens(corrupt_prompt)
    if clean_tokens.shape != corrupt_tokens.shape:
        raise ValueError("clean and corrupt prompts must tokenise to equal length.")

    c = session.to_single_token(correct)
    w = session.to_single_token(wrong)
    z_filter = lambda name: name.endswith("attn.hook_z")  # noqa: E731

    # Forward values for both runs (no grad needed for the cached *values*).
    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(
            clean_tokens, names_filter=z_filter
        )
        corrupt_logits, corrupt_cache = model.run_with_cache(
            corrupt_tokens, names_filter=z_filter
        )
    clean_diff = float(_logit_diff_tensor(clean_logits, c, w))
    corrupt_diff = float(_logit_diff_tensor(corrupt_logits, c, w))
    denom = patching_gap(clean_diff, corrupt_diff)

    # One backward pass: capture dM/dz at every layer's hook_z.
    grad_cache: dict[str, torch.Tensor] = {}

    def save_grad(grad, hook):
        grad_cache[hook.name] = grad[0] if isinstance(grad, tuple) else grad

    hooks = [
        (f"blocks.{layer}.attn.hook_z", save_grad)
        for layer in range(model.cfg.n_layers)
    ]
    model.zero_grad(set_to_none=True)
    try:
        with model.hooks(bwd_hooks=hooks):
            logits = model(clean_tokens)  # grad-enabled forward
            _logit_diff_tensor(logits, c, w).backward()
    finally:
        model.zero_grad(set_to_none=True)

    # Per-head attribution: sum (clean - corrupt) * grad over batch, pos, d_head.
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    scores = torch.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        name = f"blocks.{layer}.attn.hook_z"
        z_clean = clean_cache[name]
        z_corrupt = corrupt_cache[name]
        grad = grad_cache[name]
        contrib = (z_clean - z_corrupt) * grad  # [batch, pos, n_heads, d_head]
        scores[layer] = contrib.sum(dim=(0, 1, 3)).detach().cpu()

    # Normalise to the same scale as exact patching: fraction of the clean-corrupt gap.
    scores = scores / denom

    return PatchingResult(
        kind="head_attribution",
        scores=scores,
        row_labels=[f"L{l}" for l in range(n_layers)],
        col_labels=[f"H{h}" for h in range(n_heads)],
        clean_logit_diff=clean_diff,
        corrupt_logit_diff=corrupt_diff,
    )


# ---------------------------------------------------------------------------
# EAP-IG over all components (heads and MLPs)
# ---------------------------------------------------------------------------


def attribution_patching_components(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
    *,
    include_mlps: bool = True,
    integrated: bool = True,
    n_steps: int = 6,
) -> dict[Component, float]:
    """Attribution score for every component, optionally with integrated gradients.

    Args:
        include_mlps: Score MLP outputs alongside attention heads. On by
            default: a ranking that cannot propose an MLP will never find one,
            and on IOI the MLPs carry most of the sufficiency (see
            ``analysis/stats.py``).
        integrated: Average the gradient along the corrupt→clean path (EAP-IG)
            rather than evaluating it once at the clean point. Costs
            ``n_steps`` forward+backward passes rather than one.
        n_steps: Path samples for integrated gradients. Hanna et al. find the
            ranking stabilises by ~5; 6 is a cheap margin.

    Returns:
        ``{component: score}`` where positive means moving the component from
        its corrupt to its clean value raises the metric — i.e. it contributes
        to the correct behaviour. Scores are normalised as a fraction of the
        clean-corrupt behaviour gap, so they are comparable across prompts.
    """
    check_gradient_determinism(session)
    model = session.model
    clean_tokens = model.to_tokens(clean_prompt)
    corrupt_tokens = model.to_tokens(corrupt_prompt)
    if clean_tokens.shape != corrupt_tokens.shape:
        raise ValueError("clean and corrupt prompts must tokenise to equal length.")

    c = session.to_single_token(correct)
    w = session.to_single_token(wrong)
    embed_hook = "blocks.0.hook_resid_pre"

    def names(n: str) -> bool:
        if n == embed_hook:
            return True
        if n.endswith("attn.hook_z"):
            return True
        return include_mlps and n.endswith("hook_mlp_out")

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tokens, names_filter=names)
        corrupt_logits, corrupt_cache = model.run_with_cache(
            corrupt_tokens, names_filter=names
        )
    clean_diff = float(_logit_diff_tensor(clean_logits, c, w))
    corrupt_diff = float(_logit_diff_tensor(corrupt_logits, c, w))
    denom = clean_diff - corrupt_diff

    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    hooks = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)]
    if include_mlps:
        hooks += [f"blocks.{l}.hook_mlp_out" for l in range(n_layers)]

    # Accumulate the gradient at each point along the corrupt->clean path.
    grad_sums: dict[str, torch.Tensor] = {
        name: torch.zeros_like(clean_cache[name]) for name in hooks
    }
    alphas = (
        [(k + 0.5) / n_steps for k in range(n_steps)] if integrated else [1.0]
    )

    # Interpolate the *input embedding* between the corrupt and clean runs and
    # read the gradient at every node along that path. This is Hanna et al.'s
    # EAP-IG. An earlier version here interpolated every node's activation
    # simultaneously, which sounds equivalent and is not: forcing all nodes
    # onto the path at once means each node's gradient is measured in a model
    # state no single-node patch ever produces, and the resulting ranking
    # anti-correlated with exact patching (r = -0.86) instead of improving on
    # it. Interpolating only the input keeps the rest of the computation
    # self-consistent.
    e_clean = clean_cache[embed_hook]
    e_corrupt = corrupt_cache[embed_hook]

    for alpha in alphas:
        grad_cache: dict[str, torch.Tensor] = {}

        def save_grad(grad, hook):
            grad_cache[hook.name] = (grad[0] if isinstance(grad, tuple) else grad).detach()

        def interp(act, hook):
            return e_corrupt + alpha * (e_clean - e_corrupt)

        model.reset_hooks()
        model.add_hook(embed_hook, interp, dir="fwd")
        for name in hooks:
            model.add_hook(name, save_grad, dir="bwd")

        model.zero_grad(set_to_none=True)
        logits = model(clean_tokens)
        _logit_diff_tensor(logits, c, w).backward()
        model.reset_hooks()

        for name in hooks:
            if name in grad_cache:
                grad_sums[name] += grad_cache[name]

    scores: dict[Component, float] = {}
    for layer in range(n_layers):
        z_name = f"blocks.{layer}.attn.hook_z"
        grad = grad_sums[z_name] / len(alphas)
        contrib = (clean_cache[z_name] - corrupt_cache[z_name]) * grad
        per_head = contrib.sum(dim=(0, 1, 3)).detach().cpu()
        for h in range(n_heads):
            scores[head_component(layer, h)] = float(per_head[h]) / denom if denom else 0.0
        if include_mlps:
            m_name = f"blocks.{layer}.hook_mlp_out"
            g = grad_sums[m_name] / len(alphas)
            v = float(((clean_cache[m_name] - corrupt_cache[m_name]) * g).sum().detach())
            scores[mlp(layer)] = v / denom if denom else 0.0
    return scores


def attribution_patching_heads_ig(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
    *,
    n_steps: int = 6,
) -> PatchingResult:
    """EAP-IG restricted to attention heads, in the heatmap-friendly shape.

    Same return type as :func:`attribution_patching_heads`, so the API, the
    frontend heatmap and the demo scripts can switch between the two by
    swapping one call.
    """
    scores_map = attribution_patching_components(
        session, clean_prompt, corrupt_prompt, correct, wrong,
        include_mlps=False, integrated=True, n_steps=n_steps,
    )
    n_layers, n_heads = session.cfg.n_layers, session.cfg.n_heads
    scores = torch.zeros(n_layers, n_heads)
    for (kind, l, h), v in scores_map.items():
        if kind == "head":
            scores[l, h] = v

    model = session.model
    with torch.no_grad():
        clean_logits = model(model.to_tokens(clean_prompt))
        corrupt_logits = model(model.to_tokens(corrupt_prompt))
    return PatchingResult(
        kind="head_attribution_ig",
        scores=scores,
        row_labels=[f"L{l}" for l in range(n_layers)],
        col_labels=[f"H{h}" for h in range(n_heads)],
        clean_logit_diff=float(_logit_diff_tensor(clean_logits, session.to_single_token(correct), session.to_single_token(wrong))),
        corrupt_logit_diff=float(_logit_diff_tensor(corrupt_logits, session.to_single_token(correct), session.to_single_token(wrong))),
    )
