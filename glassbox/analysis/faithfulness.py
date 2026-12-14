"""Faithfulness — does a proposed circuit actually explain the behaviour?

This is the methodological heart of Glass Box, and the part most student
projects skip. It's easy to draw a box around a few heads and call it "the
circuit". It's much harder — and much more honest — to *measure* whether that
set of components really accounts for the behaviour. That measurement is what
separates a story from a result.

We borrow the standard circuit-evaluation idea (Wang et al. 2022; Conmy et al.
2023) and reduce it to two numbers, both anchored to the same scale:

Let the metric ``M`` be the logit difference ``logit(correct) - logit(wrong)``.

* ``M_full``   — the full model on the clean prompt (the behaviour, intact).
* ``M_corrupt``— the metric when *everything* is replaced by the corrupt run
  (the behaviour destroyed). This is our zero point.

Then, patching corrupt activations into the clean run for selected heads:

* **Sufficiency** — keep ONLY the circuit's heads clean, corrupt everything
  else. If the circuit alone reproduces the behaviour, ``M`` stays near
  ``M_full``.

      sufficiency = (M_circuit_only - M_corrupt) / (M_full - M_corrupt)

* **Necessity** — corrupt ONLY the circuit's heads, keep everything else clean.
  If the circuit is truly required, removing it collapses ``M`` toward
  ``M_corrupt``.

      necessity = (M_full - M_minus_circuit) / (M_full - M_corrupt)

Both land in roughly ``[0, 1]``. A good circuit scores high on *both*: it is
enough to do the job, and the job breaks without it. Reporting these turns
"here's a pretty circuit" into "here's a circuit that is 0.9 sufficient and
0.8 necessary."
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformer_lens.hook_points import HookPoint

from glassbox.session import Session


@dataclass
class FaithfulnessResult:
    circuit: list[tuple[int, int]]
    m_full: float
    m_corrupt: float
    m_circuit_only: float
    m_minus_circuit: float

    @property
    def sufficiency(self) -> float:
        denom = self.m_full - self.m_corrupt
        return (self.m_circuit_only - self.m_corrupt) / denom if denom else float("nan")

    @property
    def necessity(self) -> float:
        denom = self.m_full - self.m_corrupt
        return (self.m_full - self.m_minus_circuit) / denom if denom else float("nan")

    def summary(self) -> str:
        return (
            f"circuit of {len(self.circuit)} head(s): "
            f"sufficiency={self.sufficiency:.2f}, necessity={self.necessity:.2f}\n"
            f"  M_full={self.m_full:+.2f}  M_corrupt={self.m_corrupt:+.2f}  "
            f"M_circuit_only={self.m_circuit_only:+.2f}  "
            f"M_minus_circuit={self.m_minus_circuit:+.2f}"
        )


def _logit_diff(logits: torch.Tensor, c: int, w: int) -> float:
    return float(logits[0, -1, c] - logits[0, -1, w])


def circuit_faithfulness(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
    circuit: list[tuple[int, int]],
) -> FaithfulnessResult:
    """Score how sufficient and necessary ``circuit`` (a set of heads) is.

    ``circuit`` is a list of ``(layer, head)`` pairs. ``clean`` and ``corrupt``
    must tokenise to the same length (positions are patched 1:1).
    """
    model = session.model
    clean_tokens = model.to_tokens(clean_prompt)
    corrupt_tokens = model.to_tokens(corrupt_prompt)
    if clean_tokens.shape != corrupt_tokens.shape:
        raise ValueError("clean and corrupt prompts must tokenise to equal length.")

    c = session.to_single_token(correct)
    w = session.to_single_token(wrong)
    circuit_set = set(circuit)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads

    with torch.no_grad():
        clean_logits, _ = model.run_with_cache(clean_tokens)
        corrupt_logits, corrupt_cache = model.run_with_cache(corrupt_tokens)
    m_full = _logit_diff(clean_logits, c, w)
    m_corrupt = _logit_diff(corrupt_logits, c, w)

    def run_with_corrupted_heads(heads_to_corrupt: set[tuple[int, int]]) -> float:
        # Run on the clean prompt, but overwrite the chosen heads' z with the
        # corrupt run's values — i.e. "remove" exactly those heads' contribution.
        by_layer: dict[int, list[int]] = {}
        for layer, head in heads_to_corrupt:
            by_layer.setdefault(layer, []).append(head)

        def make_hook(layer: int, heads: list[int]):
            def hook(activation: torch.Tensor, hook: HookPoint):
                for head in heads:
                    activation[:, :, head, :] = corrupt_cache["z", layer][:, :, head, :]
                return activation

            return hook

        fwd_hooks = [
            (f"blocks.{layer}.attn.hook_z", make_hook(layer, hs))
            for layer, hs in by_layer.items()
        ]
        with torch.no_grad():
            logits = model.run_with_hooks(clean_tokens, fwd_hooks=fwd_hooks)
        return _logit_diff(logits, c, w)

    all_heads = {(l, h) for l in range(n_layers) for h in range(n_heads)}
    complement = all_heads - circuit_set

    # Sufficiency: corrupt the complement, keep the circuit clean.
    m_circuit_only = run_with_corrupted_heads(complement)
    # Necessity: corrupt the circuit, keep the complement clean.
    m_minus_circuit = run_with_corrupted_heads(circuit_set)

    return FaithfulnessResult(
        circuit=list(circuit),
        m_full=m_full,
        m_corrupt=m_corrupt,
        m_circuit_only=m_circuit_only,
        m_minus_circuit=m_minus_circuit,
    )


# ---------------------------------------------------------------------------
# Research-grade faithfulness: many prompts × pluggable metric × pluggable
# ablation, with confidence intervals.
# ---------------------------------------------------------------------------
#
# The single-pair scorer above is perfect for the interactive tool, but a
# faithfulness *verdict* is a statistical claim about a task distribution, and
# Miller et al. (2024) showed the verdict moves with the experimenter's
# choices. This section makes every choice explicit and sweepable:
#
# * metric   — "logit_diff" | "prob_diff" | "kl"
# * ablation — how a head is "removed":
#     "patch"    corrupt-prompt activations (noising; needs aligned pairs)
#     "zero"     zeros (off-distribution, but the common default)
#     "mean"     the head's mean output over the corrupt distribution
#     "resample" another prompt's activations (interchange intervention)
#
# The reference point ("behaviour destroyed") is *all heads ablated with the
# same method*, so scores are comparable across ablation types — patching's
# corrupt-run logits and zero-ablation's collapsed logits are otherwise
# different scales.
#
# For logit_diff / prob_diff (signed metrics M):
#     sufficiency = (M_circuit_only - M_ref) / (M_full - M_ref)
#     necessity   = (M_full - M_minus_circuit) / (M_full - M_ref)
# For KL (a divergence from the intact model, lower = closer):
#     sufficiency = 1 - KL(full ‖ circuit_only) / KL(full ‖ ref)
#     necessity   =     KL(full ‖ minus_circuit) / KL(full ‖ ref)
# All land near [0, 1] with the same reading: high sufficiency = the circuit
# alone reproduces the behaviour; high necessity = the behaviour dies without it.

from typing import Sequence

from glassbox.analysis.components import (
    ABLATIONS,
    Ablator,
    Component,
    all_components,
    build_replacements,
    cache_filter,
    label,
    parse_components,
    validate,
)
from glassbox.tasks.base import PromptPair

METRICS = ("logit_diff", "prob_diff", "kl")


@dataclass
class BatchFaithfulnessResult:
    """Faithfulness of one circuit over a prompt distribution.

    ``*_ci`` are 95% bootstrap confidence intervals over prompt pairs — the
    honest error bars that single-prompt demos can't give you. ``*_per_pair``
    is kept so downstream code can run *paired* tests between two circuits on
    the same prompts, which is far more powerful than comparing two CIs by eye
    (see ``analysis/stats.py``).
    """

    circuit: list[Component]
    metric: str
    ablation: str
    n_pairs: int
    sufficiency: float
    necessity: float
    sufficiency_ci: tuple[float, float]
    necessity_ci: tuple[float, float]
    sufficiency_per_pair: list[float]
    necessity_per_pair: list[float]
    include_mlps: bool = True

    def summary(self) -> str:
        s_lo, s_hi = self.sufficiency_ci
        n_lo, n_hi = self.necessity_ci
        return (
            f"[{self.metric}/{self.ablation}] circuit of {len(self.circuit)} node(s), "
            f"n={self.n_pairs}: sufficiency={self.sufficiency:.2f} "
            f"[{s_lo:.2f},{s_hi:.2f}]  necessity={self.necessity:.2f} "
            f"[{n_lo:.2f},{n_hi:.2f}]"
        )

    @property
    def labels(self) -> list[str]:
        return [label(c) for c in self.circuit]


def _bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean."""
    import random as _random

    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = _random.Random(seed)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def _final_metrics(
    logits: torch.Tensor,
    correct_ids: torch.Tensor,
    wrong_ids: torch.Tensor,
    metric: str,
    full_logprobs: torch.Tensor | None,
) -> torch.Tensor:
    """Per-batch-element metric at the final position. Shape ``[batch]``."""
    last = logits[:, -1]  # [batch, d_vocab]
    idx = torch.arange(last.shape[0], device=last.device)
    if metric == "logit_diff":
        return last[idx, correct_ids] - last[idx, wrong_ids]
    if metric == "prob_diff":
        probs = last.softmax(-1)
        return probs[idx, correct_ids] - probs[idx, wrong_ids]
    if metric == "kl":
        # KL(full ‖ this run) at the final position, per element.
        logq = last.log_softmax(-1)
        p = full_logprobs.exp()
        return (p * (full_logprobs - logq)).sum(-1)
    raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")


def batch_circuit_faithfulness(
    session: Session,
    pairs: Sequence[PromptPair],
    circuit: Sequence,
    *,
    metric: str = "logit_diff",
    ablation: str = "patch",
    batch_size: int = 16,
    include_mlps: bool = True,
    n_resamples: int = 4,
    seed: int = 0,
) -> BatchFaithfulnessResult:
    """Score a circuit's sufficiency and necessity over a prompt distribution.

    Runs three ablated forward passes per batch (circuit-only, minus-circuit,
    everything = the reference) plus the clean and corrupt caches, under the
    chosen ``metric`` × ``ablation`` combination. Pairs are grouped by token
    length so every method stays position-aligned.

    Args:
        circuit: Components — ``[[9, 9], ...]`` heads, ``["mlp", 5]``, or
            canonical ``("head", 9, 9)`` triples.
        include_mlps: Whether MLPs are part of the ablatable graph. This is
            **on by default and it matters**: with MLPs excluded, "ablate
            everything except the circuit" leaves every MLP intact, so a set of
            heads can look sufficient purely because the MLPs were never
            removed. Turn it off only to reproduce head-only prior work.
        n_resamples: Draws averaged over for ``ablation="resample"``.
        seed: Makes resample ablation reproducible.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if ablation not in ABLATIONS:
        raise ValueError(f"ablation must be one of {ABLATIONS}, got {ablation!r}")

    model = session.model
    components = parse_components(circuit)
    validate(model.cfg, components)
    circuit_set = set(components)
    universe = all_components(model.cfg, include_mlps=include_mlps)
    complement = universe - circuit_set

    # Group by clean-token length (corrupt is validated equal at generation).
    groups: dict[int, list[PromptPair]] = {}
    for p in pairs:
        groups.setdefault(model.to_tokens(p.clean).shape[1], []).append(p)

    suff_all: list[float] = []
    nec_all: list[float] = []

    for _, group in sorted(groups.items()):
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            s, n = _faithfulness_chunk(
                session, chunk, circuit_set, complement, universe,
                metric, ablation, include_mlps, n_resamples, seed,
            )
            suff_all.extend(s)
            nec_all.extend(n)

    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    return BatchFaithfulnessResult(
        circuit=components,
        metric=metric,
        ablation=ablation,
        n_pairs=len(suff_all),
        sufficiency=mean(suff_all),
        necessity=mean(nec_all),
        sufficiency_ci=_bootstrap_ci(suff_all),
        necessity_ci=_bootstrap_ci(nec_all),
        sufficiency_per_pair=suff_all,
        necessity_per_pair=nec_all,
        include_mlps=include_mlps,
    )


def _faithfulness_chunk(
    session: Session,
    chunk: Sequence[PromptPair],
    circuit_set: set[Component],
    complement: set[Component],
    universe: set[Component],
    metric: str,
    ablation: str,
    include_mlps: bool,
    n_resamples: int,
    seed: int,
) -> tuple[list[float], list[float]]:
    """Sufficiency/necessity per pair for one equal-length batch of pairs."""
    model = session.model
    names = cache_filter(include_mlps=include_mlps)

    clean_tokens = torch.cat([model.to_tokens(p.clean) for p in chunk], dim=0)
    corrupt_tokens = torch.cat([model.to_tokens(p.corrupt) for p in chunk], dim=0)
    correct_ids = torch.tensor(
        [session.to_single_token(p.correct) for p in chunk], device=clean_tokens.device
    )
    wrong_ids = torch.tensor(
        [session.to_single_token(p.wrong) for p in chunk], device=clean_tokens.device
    )

    with torch.no_grad():
        clean_logits, _ = model.run_with_cache(clean_tokens, names_filter=names)
        _, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=names)

    full_logprobs = clean_logits[:, -1].log_softmax(-1) if metric == "kl" else None
    m_full = _final_metrics(clean_logits, correct_ids, wrong_ids, metric, full_logprobs)

    replacements = build_replacements(
        corrupt_cache, model.cfg, ablation,
        include_mlps=include_mlps, n_resamples=n_resamples, seed=seed,
    )
    ablator = Ablator(model, clean_tokens, replacements)

    def run(components) -> torch.Tensor:
        logits = ablator.run(components)
        return _final_metrics(logits, correct_ids, wrong_ids, metric, full_logprobs)

    m_circuit_only = run(complement)   # keep only the circuit
    m_minus = run(circuit_set)         # remove only the circuit
    m_ref = run(universe)              # remove everything — the zero point

    suff: list[float] = []
    nec: list[float] = []
    for i in range(clean_tokens.shape[0]):
        if metric == "kl":
            ref = float(m_ref[i])
            if ref < 1e-6:
                continue  # ablating everything barely moved the model — skip
            suff.append(1.0 - float(m_circuit_only[i]) / ref)
            nec.append(float(m_minus[i]) / ref)
        else:
            denom = float(m_full[i] - m_ref[i])
            if abs(denom) < 1e-6:
                continue
            suff.append(float(m_circuit_only[i] - m_ref[i]) / denom)
            nec.append(float(m_full[i] - m_minus[i]) / denom)
    return suff, nec
