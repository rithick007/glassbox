"""Activation patching — the causal workhorse of mechanistic interpretability.

Correlation vs causation
------------------------
Attention heatmaps and the logit lens are *observational*: they show what
correlates with the output. They can mislead. Activation patching is
*interventional* — it answers "does this component actually **cause** the
behaviour?" — and it's the method the field trusts.

The recipe (causal mediation analysis)
--------------------------------------
1. Pick two prompts that differ minimally but should give different answers:

   * **clean**   "When Mary and John went to the store, John gave a drink to" → " Mary"
   * **corrupt** "When John and Mary went to the store, Mary gave a drink to" → " John"

   (We just swap the names. The structure — and token length — is identical.)

2. Define a single number that measures the behaviour: the **logit difference**
   ``logit(" Mary") - logit(" John")`` at the final position. It's large and
   positive on the clean prompt, and negative on the corrupt one.

3. Run the **corrupt** prompt, but reach in and overwrite *one component's*
   activation with the value it had on the **clean** run. Re-measure the logit
   difference. If that single patch drags the answer back toward " Mary", that
   component was carrying the information that distinguishes the two cases.

We report a **normalised recovery** score per component::

    score = (patched_diff - corrupt_diff) / (clean_diff - corrupt_diff)

``1.0`` = patching this one component fully restores clean behaviour;
``0.0`` = it makes no difference. Sweeping every component gives the heatmaps
that reveal a circuit. For IOI in GPT-2 small you'll see a handful of late-layer
heads (the "name mover" heads) light up — exactly as the literature reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from transformer_lens import HookedTransformer
from transformer_lens.hook_points import HookPoint

from glassbox.session import Session


@dataclass
class PatchingResult:
    """Per-component recovery scores from an activation-patching sweep.

    Attributes:
        kind: ``"resid_pre"`` (layer × position grid) or ``"head"`` (layer × head).
        scores: Normalised recovery, shape ``[n_rows, n_cols]``.
        row_labels / col_labels: Axis labels for plotting/tables.
        clean_logit_diff / corrupt_logit_diff: The two reference metrics.
    """

    kind: str
    scores: torch.Tensor
    row_labels: list[str]
    col_labels: list[str]
    clean_logit_diff: float
    corrupt_logit_diff: float

    def top(self, n: int = 5) -> list[tuple[str, str, float]]:
        """The ``n`` highest-scoring cells as ``(row, col, score)`` tuples."""
        flat = self.scores.flatten()
        n = min(n, flat.numel())
        idx = flat.topk(n).indices
        n_cols = self.scores.shape[1]
        out = []
        for k in idx:
            r, c = divmod(int(k), n_cols)
            out.append((self.row_labels[r], self.col_labels[c], float(flat[k])))
        return out


def _logit_diff(logits: torch.Tensor, correct_id: int, wrong_id: int) -> float:
    """``logit(correct) - logit(wrong)`` at the final sequence position."""
    last = logits[0, -1]
    return float(last[correct_id] - last[wrong_id])


def patching_gap(clean_diff: float, corrupt_diff: float) -> float:
    """Return the normalizer for recovery when the prompts separate behavior."""
    gap = clean_diff - corrupt_diff
    if not isfinite(gap) or abs(gap) < 1e-6:
        raise ValueError(
            "The clean and corrupt prompts do not produce a measurable logit gap. "
            "Choose a corruption that changes the model's preference between the answer tokens."
        )
    return gap


def _check_aligned(session: Session, clean: str, corrupt: str) -> tuple:
    """Tokenise both prompts and require equal length (positions must align)."""
    clean_tokens = session.model.to_tokens(clean)
    corrupt_tokens = session.model.to_tokens(corrupt)
    if clean_tokens.shape != corrupt_tokens.shape:
        raise ValueError(
            "clean and corrupt prompts must tokenise to the same length for "
            f"position-aligned patching (got {clean_tokens.shape[1]} vs "
            f"{corrupt_tokens.shape[1]}). Use minimally different prompts."
        )
    return clean_tokens, corrupt_tokens


def activation_patching_resid(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
) -> PatchingResult:
    """Patch the residual stream at every (layer, position).

    This is the "where does the decisive information live, and when?" view. A
    bright cell at (layer L, position P) means: injecting the clean residual
    stream at layer L, position P into the corrupt run restores the answer — so
    the information needed for the answer is present there.
    """
    model = session.model
    clean_tokens, corrupt_tokens = _check_aligned(session, clean_prompt, corrupt_prompt)
    correct_id = session.to_single_token(correct)
    wrong_id = session.to_single_token(wrong)

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tokens)
        corrupt_logits, _ = model.run_with_cache(corrupt_tokens)
    clean_diff = _logit_diff(clean_logits, correct_id, wrong_id)
    corrupt_diff = _logit_diff(corrupt_logits, correct_id, wrong_id)
    denom = patching_gap(clean_diff, corrupt_diff)

    n_layers = model.cfg.n_layers
    seq_len = clean_tokens.shape[1]
    scores = torch.zeros(n_layers, seq_len)

    def patch_position(activation: torch.Tensor, hook: HookPoint, *, pos: int, layer: int):
        # activation: [batch, seq, d_model] of the *corrupt* run. Overwrite the
        # single position with the clean activation captured earlier.
        activation[:, pos, :] = clean_cache["resid_pre", layer][:, pos, :]
        return activation

    with torch.no_grad():
        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.hook_resid_pre"
            for pos in range(seq_len):
                patched_logits = model.run_with_hooks(
                    corrupt_tokens,
                    fwd_hooks=[
                        (
                            hook_name,
                            lambda a, hook, p=pos, l=layer: patch_position(a, hook, pos=p, layer=l),
                        )
                    ],
                )
                patched_diff = _logit_diff(patched_logits, correct_id, wrong_id)
                scores[layer, pos] = (patched_diff - corrupt_diff) / denom

    str_tokens = session.model.to_str_tokens(clean_prompt)
    return PatchingResult(
        kind="resid_pre",
        scores=scores,
        row_labels=[f"L{l}" for l in range(n_layers)],
        col_labels=[f"{i}:{t}" for i, t in enumerate(str_tokens)],
        clean_logit_diff=clean_diff,
        corrupt_logit_diff=corrupt_diff,
    )


def activation_patching_heads(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
) -> PatchingResult:
    """Patch each attention head's output (``z``) over all positions.

    This is the "which heads matter?" view. For IOI you should see a few
    late-layer heads dominate — the name-mover heads (famously L9H9, L9H6,
    L10H0 in GPT-2 small) that copy the indirect-object name to the final
    position.
    """
    model = session.model
    clean_tokens, corrupt_tokens = _check_aligned(session, clean_prompt, corrupt_prompt)
    correct_id = session.to_single_token(correct)
    wrong_id = session.to_single_token(wrong)

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tokens)
        corrupt_logits, _ = model.run_with_cache(corrupt_tokens)
    clean_diff = _logit_diff(clean_logits, correct_id, wrong_id)
    corrupt_diff = _logit_diff(corrupt_logits, correct_id, wrong_id)
    denom = patching_gap(clean_diff, corrupt_diff)

    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    scores = torch.zeros(n_layers, n_heads)

    def patch_head(activation: torch.Tensor, hook: HookPoint, *, head: int, layer: int):
        # activation: [batch, seq, n_heads, d_head] — the per-head outputs.
        activation[:, :, head, :] = clean_cache["z", layer][:, :, head, :]
        return activation

    with torch.no_grad():
        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.attn.hook_z"
            for head in range(n_heads):
                patched_logits = model.run_with_hooks(
                    corrupt_tokens,
                    fwd_hooks=[
                        (
                            hook_name,
                            lambda a, hook, hd=head, l=layer: patch_head(a, hook, head=hd, layer=l),
                        )
                    ],
                )
                patched_diff = _logit_diff(patched_logits, correct_id, wrong_id)
                scores[layer, head] = (patched_diff - corrupt_diff) / denom

    return PatchingResult(
        kind="head",
        scores=scores,
        row_labels=[f"L{l}" for l in range(n_layers)],
        col_labels=[f"H{h}" for h in range(n_heads)],
        clean_logit_diff=clean_diff,
        corrupt_logit_diff=corrupt_diff,
    )


def exact_patching_components(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
    *,
    include_mlps: bool = True,
) -> dict:
    """Exact patching recovery for every component — heads *and* MLPs.

    The gold-standard ranking, and the honest baseline for attribution methods.
    :func:`activation_patching_heads` sweeps heads only, which quietly makes
    "top-k by exact patching" a head-only baseline even when the method it is
    compared against can propose MLPs. On IOI that is not a level comparison:
    the MLPs carry most of the sufficiency, so a head-only baseline is
    handicapped by its vocabulary rather than by its ranking.

    Cost is one forward pass per component (156 for GPT-2 small with MLPs),
    versus ``n_steps`` for EAP-IG — which is the whole reason attribution
    methods exist.

    Returns:
        ``{component: recovery}`` on the same normalised scale as
        :class:`PatchingResult`: 1.0 means patching that component alone fully
        restores clean behaviour.
    """
    from glassbox.analysis.components import cache_filter, head, hook_name, mlp

    model = session.model
    clean_tokens, corrupt_tokens = _check_aligned(session, clean_prompt, corrupt_prompt)
    correct_id = session.to_single_token(correct)
    wrong_id = session.to_single_token(wrong)
    names = cache_filter(include_mlps=include_mlps)

    with torch.no_grad():
        clean_logits, clean_cache = model.run_with_cache(clean_tokens, names_filter=names)
        corrupt_logits, _ = model.run_with_cache(corrupt_tokens, names_filter=names)
    clean_diff = _logit_diff(clean_logits, correct_id, wrong_id)
    corrupt_diff = _logit_diff(corrupt_logits, correct_id, wrong_id)
    denom = clean_diff - corrupt_diff or 1.0

    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    components = [head(l, h) for l in range(n_layers) for h in range(n_heads)]
    if include_mlps:
        components += [mlp(l) for l in range(n_layers)]

    scores: dict = {}
    with torch.no_grad():
        for c in components:
            kind, layer, index = c
            name = hook_name(c)
            source = clean_cache[name]

            def patch(act, hook, _k=kind, _i=index, _src=source):
                if _k == "head":
                    act[:, :, _i, :] = _src[:, :, _i, :]
                else:
                    act[:] = _src
                return act

            patched = model.run_with_hooks(corrupt_tokens, fwd_hooks=[(name, patch)])
            scores[c] = (_logit_diff(patched, correct_id, wrong_id) - corrupt_diff) / denom
    return scores
