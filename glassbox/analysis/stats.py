"""Statistics — turning "the verdict moves a lot" into a number.

The problem with the qualitative claim
--------------------------------------
"Circuit-faithfulness verdicts are unstable under experimenter choices" is the
kind of statement everyone nods at and nobody can act on. It does not say
*which* choice matters, by how much, or whether any observed gap survives the
noise of a finite prompt sample. Two circuits whose confidence intervals
overlap are routinely reported as different, and two settings that differ by
0.02 are reported alongside two that differ by 0.9 as though both were
"instability".

This module supplies the three things that fix that:

1. :func:`paired_bootstrap` — because every circuit in the grid is scored on
   the *same* prompts, the right comparison is paired. Pairing removes
   between-prompt variance, which is the dominant term, and routinely turns
   "overlapping CIs, no conclusion" into a clean significant difference.
2. :func:`holm_bonferroni` — a full grid is hundreds of comparisons. Reporting
   the significant ones without correction guarantees false positives; Holm is
   uniformly more powerful than Bonferroni at the same guarantee.
3. :func:`variance_decomposition` — the headline. Given the grid, attribute the
   variance in the verdict to each experimenter choice. This is what converts
   the paper's claim from "verdicts are unstable" into "ablation *scope*
   accounts for X% of the variance in sufficiency, more than metric, ablation
   method and prompt distribution combined."
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass
class PairedResult:
    """Difference between two circuits scored on the same prompts."""

    mean_difference: float
    ci: tuple[float, float]
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        """Whether the 95% CI excludes zero."""
        lo, hi = self.ci
        return (lo > 0) or (hi < 0)

    def summary(self) -> str:
        lo, hi = self.ci
        star = "*" if self.significant else " "
        return (
            f"{star} diff={self.mean_difference:+.3f} [{lo:+.3f},{hi:+.3f}] "
            f"p={self.p_value:.4f} (n={self.n} paired)"
        )


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 5000,
    seed: int = 0,
) -> PairedResult:
    """Bootstrap the mean of ``a - b`` over paired observations.

    Args:
        a, b: Per-prompt scores for two circuits/settings, in the *same prompt
            order*. Mismatched lengths are an error rather than a silent
            truncation — a length mismatch means the two runs dropped different
            prompts (the degenerate-denominator skip in ``faithfulness.py``),
            and pairing them by index would compare different prompts.

    Returns:
        The mean paired difference, a 95% percentile CI, and a two-sided
        p-value from the bootstrap null (the fraction of resamples whose mean
        difference falls on the other side of zero, doubled).
    """
    if len(a) != len(b):
        raise ValueError(
            f"paired comparison needs equal-length score vectors, got "
            f"{len(a)} and {len(b)} — these were not scored on the same prompts."
        )
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n < 2:
        return PairedResult(
            mean_difference=diffs[0] if diffs else float("nan"),
            ci=(float("nan"), float("nan")),
            p_value=float("nan"),
            n=n,
        )

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]

    observed = sum(diffs) / n
    # Two-sided bootstrap p: how often a resample lands on the far side of 0.
    if observed >= 0:
        tail = sum(1 for m in means if m <= 0)
    else:
        tail = sum(1 for m in means if m >= 0)
    p = min(1.0, 2.0 * tail / n_boot)

    return PairedResult(mean_difference=observed, ci=(lo, hi), p_value=p, n=n)


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni step-down correction for multiple comparisons.

    Returns a list of reject/keep decisions aligned with the input order.
    Uniformly more powerful than plain Bonferroni while controlling the same
    family-wise error rate, which matters when a grid produces hundreds of
    comparisons and a naive Bonferroni would leave nothing significant.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    reject = [False] * m
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        if p_values[idx] <= threshold:
            reject[idx] = True
        else:
            break  # step-down: everything larger is also kept
    return reject


@dataclass
class VarianceDecomposition:
    """How much of the variance in a verdict each experimenter choice explains."""

    response: str
    n_cells: int
    total_variance: float
    # factor -> fraction of total variance explained (eta-squared)
    explained: dict[str, float]
    # factor -> (min, max) of the factor's group means, i.e. the swing it causes
    swing: dict[str, tuple[float, float]]

    def ranked(self) -> list[tuple[str, float]]:
        return sorted(self.explained.items(), key=lambda kv: kv[1], reverse=True)

    def summary(self) -> str:
        lines = [
            f"variance in {self.response} across {self.n_cells} grid cells "
            f"(total variance {self.total_variance:.4f}):"
        ]
        for factor, frac in self.ranked():
            lo, hi = self.swing[factor]
            lines.append(
                f"  {factor:<22} {frac * 100:5.1f}%  "
                f"group means span {lo:+.3f} .. {hi:+.3f}  (swing {hi - lo:.3f})"
            )
        residual = 1.0 - sum(self.explained.values())
        lines.append(f"  {'(interactions/residual)':<22} {residual * 100:5.1f}%")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "response": self.response,
            "n_cells": self.n_cells,
            "total_variance": self.total_variance,
            "explained": self.explained,
            "swing": {k: list(v) for k, v in self.swing.items()},
        }


def variance_decomposition(
    cells: Sequence[dict],
    factors: Sequence[str],
    response: str = "sufficiency",
    *,
    interactions: bool = True,
    top_interactions: int = 6,
) -> VarianceDecomposition:
    """Attribute variance in a grid response to each experimenter choice.

    Reports a one-way eta-squared per factor — how much of the total sum of
    squares is explained by differences between that factor's levels — and,
    with ``interactions=True``, the largest two-way interaction terms.

    **The interaction terms are not optional in practice.** On this grid the
    main effects are small and ~95% of the variance in sufficiency sits in
    interactions, which is a substantive finding rather than a nuisance: the
    experimenter choices are not independently harmful, they are harmful *in
    combination*. Ablation scope barely registers as a main effect because,
    averaged over zero/mean/resample ablations (where sufficiency is near zero
    under either scope), the marginal difference is small. Conditional on the
    protocol the literature actually uses — corrupt-patching with a logit
    difference — the same choice swings the verdict by ~0.98. A decomposition
    that only reported main effects would therefore have concluded that scope
    does not matter, which is exactly backwards.

    Args:
        cells: The grid, one dict per cell, each carrying every factor key and
            the response key.
        factors: Which keys are experimenter choices, e.g.
            ``["metric", "ablation", "scope", "template_set", "model"]``.
        response: Which key to decompose, e.g. ``"sufficiency"``.
        interactions: Also compute two-way interaction terms.
        top_interactions: How many of the largest to keep.

    Returns:
        A :class:`VarianceDecomposition`. Cells whose response is NaN are
        dropped (they are the degenerate-denominator cases) and the count is
        reported, rather than being allowed to poison the mean.
    """
    values = [
        c for c in cells
        if response in c and c[response] is not None and c[response] == c[response]
    ]
    n = len(values)
    if n < 2:
        return VarianceDecomposition(response, n, 0.0, {}, {})

    ys = [float(c[response]) for c in values]
    grand = sum(ys) / n
    ss_total = sum((y - grand) ** 2 for y in ys)
    if ss_total <= 0:
        return VarianceDecomposition(
            response, n, 0.0, {f: 0.0 for f in factors}, {f: (grand, grand) for f in factors}
        )

    def group_ss(keys: Sequence[str]) -> tuple[float, list[float]]:
        """Between-group sum of squares for a (possibly joint) grouping."""
        groups: dict[object, list[float]] = {}
        for c, y in zip(values, ys):
            groups.setdefault(tuple(c.get(k) for k in keys), []).append(y)
        ss = 0.0
        means: list[float] = []
        for level_values in groups.values():
            m = sum(level_values) / len(level_values)
            means.append(m)
            ss += len(level_values) * (m - grand) ** 2
        return ss, means

    explained: dict[str, float] = {}
    swing: dict[str, tuple[float, float]] = {}
    varied: list[str] = []
    for factor in factors:
        levels = {c.get(factor) for c in values}
        if len(levels) < 2:
            continue  # factor was not varied — it explains nothing by construction
        varied.append(factor)
        ss, means = group_ss([factor])
        explained[factor] = ss / ss_total
        swing[factor] = (min(means), max(means))

    if interactions:
        pairs: list[tuple[str, float, tuple[float, float]]] = []
        for i, a in enumerate(varied):
            for b in varied[i + 1 :]:
                ss_joint, means = group_ss([a, b])
                # Interaction = variance explained jointly beyond the two main
                # effects. Clamped at zero: with unbalanced cell counts the
                # main effects are not orthogonal and the difference can go
                # slightly negative, which is an artifact, not a negative
                # amount of explained variance.
                inter = max(0.0, ss_joint - explained[a] * ss_total - explained[b] * ss_total)
                pairs.append((f"{a} x {b}", inter / ss_total, (min(means), max(means))))
        pairs.sort(key=lambda t: t[1], reverse=True)
        for name, frac, span in pairs[:top_interactions]:
            explained[name] = frac
            swing[name] = span

    return VarianceDecomposition(
        response=response,
        n_cells=n,
        total_variance=ss_total / (n - 1),
        explained=explained,
        swing=swing,
    )


def conditional_effect(
    cells: Sequence[dict],
    factor: str,
    response: str = "sufficiency",
    *,
    given: dict | None = None,
) -> dict[object, float]:
    """Mean response per level of ``factor``, restricted to cells matching ``given``.

    The honest way to report an effect that lives in an interaction: rather
    than quoting a marginal mean that averages over settings nobody uses, fix
    the protocol (``given={"ablation": "patch", "metric": "logit_diff"}``) and
    show what the choice does *there*.
    """
    given = given or {}
    out: dict[object, list[float]] = {}
    for c in cells:
        if any(c.get(k) != v for k, v in given.items()):
            continue
        y = c.get(response)
        if y is None or y != y:
            continue
        out.setdefault(c.get(factor), []).append(float(y))
    return {k: sum(v) / len(v) for k, v in out.items() if v}


def bootstrap_ci(
    values: Sequence[float], *, n_boot: int = 5000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean — the unpaired counterpart."""
    vals = [v for v in values if v == v]
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(
        sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return (means[int((alpha / 2) * n_boot)], means[int((1 - alpha / 2) * n_boot)])


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired Cohen's d — effect size, so a significant result can still be small."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n < 2:
        return float("nan")
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var)
    return mean / sd if sd > 0 else float("inf") if mean else 0.0
