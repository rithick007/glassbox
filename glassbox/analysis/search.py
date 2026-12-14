"""Faithfulness-guided circuit search — select circuits *for* faithfulness.

The problem with top-k circuits
-------------------------------
The standard recipe for automated circuit discovery is: score every component
(with attribution patching or an exact sweep), sort, and keep the top k. But
the score used for ranking is a *per-component marginal effect*, not the
faithfulness of the resulting *set*. Components interact — backup heads take
over when a name mover is ablated, negative heads push the other way — so the
top-k set routinely isn't the most faithful set of size k.

The constructive fix
--------------------
Search for the circuit *by* the metric we actually care about:

1. **Forward pass:** seeded by an attribution ranking (cheap triage), greedily
   add the component with the best marginal *sufficiency* gain, re-evaluating
   the true batched faithfulness at every step.
2. **Backward prune:** drop components whose removal costs less than ``eps``
   sufficiency — keeping the circuit minimal (which is what drives necessity).

The output is a faithfulness *path*: for every circuit size, the best circuit
found and its sufficiency/necessity with the same measured rigour as
``batch_circuit_faithfulness``. Plotting greedy-vs-top-k paths gives the
Pareto-dominance figure.

Search over MLPs too
--------------------
The candidate pool contains attention heads *and* MLPs. This is not a
convenience: with MLPs excluded from the ablatable graph, a set of heads scores
~0.99 sufficiency on IOI, and with them included the same set scores ~0.01 (see
``analysis/stats.py`` and RESEARCH.md). A search restricted to heads would
therefore optimise a quantity that is an artifact of what it refuses to ablate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from glassbox.analysis.components import (
    ABLATIONS,
    Ablator,
    Component,
    all_components,
    build_replacements,
    cache_filter,
    label,
    mlp,
    parse_components,
)
from glassbox.analysis.eap import attribution_patching_heads
from glassbox.analysis.faithfulness import METRICS, _final_metrics
from glassbox.session import Session
from glassbox.tasks.base import PromptPair


@dataclass
class SearchPoint:
    """One circuit on the search path, with its measured faithfulness."""

    size: int
    circuit: list[Component]
    sufficiency: float
    necessity: float

    @property
    def labels(self) -> list[str]:
        return [label(c) for c in self.circuit]


@dataclass
class SearchResult:
    method: str  # "greedy" | "topk_eap" | "topk_exact"
    metric: str
    ablation: str
    n_pairs: int
    include_mlps: bool = True
    points: list[SearchPoint] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "metric": self.metric,
            "ablation": self.ablation,
            "n_pairs": self.n_pairs,
            "include_mlps": self.include_mlps,
            "points": [
                {
                    "size": p.size,
                    "circuit": [list(c) for c in p.circuit],
                    "labels": p.labels,
                    "sufficiency": p.sufficiency,
                    "necessity": p.necessity,
                }
                for p in self.points
            ],
        }


class FaithfulnessEvaluator:
    """Precomputes everything reusable so one circuit evaluation = one forward pass.

    ``batch_circuit_faithfulness`` recomputes caches and the all-ablated
    reference on every call — fine for one verdict, wasteful inside a search
    loop that evaluates hundreds of candidate circuits on the *same* prompts.
    This evaluator runs the clean/corrupt/reference passes once, then answers
    ``sufficiency(circuit)`` / ``necessity(circuit)`` with a single hooked run.
    """

    def __init__(
        self,
        session: Session,
        pairs: Sequence[PromptPair],
        *,
        metric: str = "logit_diff",
        ablation: str = "patch",
        batch_size: int = 16,
        include_mlps: bool = True,
        n_resamples: int = 4,
        seed: int = 0,
    ) -> None:
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        if ablation not in ABLATIONS:
            raise ValueError(f"ablation must be one of {ABLATIONS}, got {ablation!r}")
        self.session = session
        self.metric = metric
        self.ablation = ablation
        self.include_mlps = include_mlps
        self.n_resamples = n_resamples
        self.seed = seed
        model = session.model
        self.cfg = model.cfg
        self.all = all_components(model.cfg, include_mlps=include_mlps)

        groups: dict[int, list[PromptPair]] = {}
        for p in pairs:
            groups.setdefault(model.to_tokens(p.clean).shape[1], []).append(p)
        self._chunks: list[dict] = []
        for _, group in sorted(groups.items()):
            for start in range(0, len(group), batch_size):
                self._chunks.append(self._prepare(group[start : start + batch_size]))
        self.n_pairs = sum(c["n"] for c in self._chunks)

    def _prepare(self, chunk: Sequence[PromptPair]) -> dict:
        model, session = self.session.model, self.session
        names = cache_filter(include_mlps=self.include_mlps)
        clean_tokens = torch.cat([model.to_tokens(p.clean) for p in chunk], dim=0)
        corrupt_tokens = torch.cat([model.to_tokens(p.corrupt) for p in chunk], dim=0)
        correct_ids = torch.tensor(
            [session.to_single_token(p.correct) for p in chunk],
            device=clean_tokens.device,
        )
        wrong_ids = torch.tensor(
            [session.to_single_token(p.wrong) for p in chunk],
            device=clean_tokens.device,
        )
        with torch.no_grad():
            clean_logits, _ = model.run_with_cache(clean_tokens, names_filter=names)
            _, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=names)

        full_logprobs = (
            clean_logits[:, -1].log_softmax(-1) if self.metric == "kl" else None
        )
        replacements = build_replacements(
            corrupt_cache, self.cfg, self.ablation,
            include_mlps=self.include_mlps,
            n_resamples=self.n_resamples,
            seed=self.seed,
        )
        state = {
            "n": clean_tokens.shape[0],
            "ablator": Ablator(model, clean_tokens, replacements),
            "correct_ids": correct_ids,
            "wrong_ids": wrong_ids,
            "full_logprobs": full_logprobs,
            "m_full": _final_metrics(
                clean_logits, correct_ids, wrong_ids, self.metric, full_logprobs
            ),
        }
        state["m_ref"] = self._run(state, self.all)
        return state

    def _run(self, state: dict, components) -> torch.Tensor:
        logits = state["ablator"].run(components)
        return _final_metrics(
            logits,
            state["correct_ids"],
            state["wrong_ids"],
            self.metric,
            state["full_logprobs"],
        )

    def _normalised(self, state: dict, m_run: torch.Tensor, kind: str) -> list[float]:
        out = []
        for i in range(m_run.shape[0]):
            if self.metric == "kl":
                ref = float(state["m_ref"][i])
                if ref < 1e-6:
                    continue
                val = float(m_run[i]) / ref
                out.append(1.0 - val if kind == "sufficiency" else val)
            else:
                denom = float(state["m_full"][i] - state["m_ref"][i])
                if abs(denom) < 1e-6:
                    continue
                if kind == "sufficiency":
                    out.append(float(m_run[i] - state["m_ref"][i]) / denom)
                else:
                    out.append(float(state["m_full"][i] - m_run[i]) / denom)
        return out

    def sufficiency(self, circuit) -> float:
        """Mean sufficiency of ``circuit`` (ablate the complement). One run per chunk."""
        circuit = set(parse_components(circuit))
        vals: list[float] = []
        for state in self._chunks:
            vals.extend(
                self._normalised(state, self._run(state, self.all - circuit), "sufficiency")
            )
        return sum(vals) / len(vals) if vals else float("nan")

    def necessity(self, circuit) -> float:
        """Mean necessity of ``circuit`` (ablate the circuit itself)."""
        circuit = set(parse_components(circuit))
        vals: list[float] = []
        for state in self._chunks:
            vals.extend(
                self._normalised(state, self._run(state, circuit), "necessity")
            )
        return sum(vals) / len(vals) if vals else float("nan")


def eap_head_ranking(
    session: Session,
    pairs: Sequence[PromptPair],
    *,
    n_rank_pairs: int = 8,
    include_mlps: bool = True,
    integrated: bool = True,
) -> list[Component]:
    """Rank all components by attribution over several pairs — the cheap triage.

    One forward + one backward pass per pair (``integrated=False``) or
    ``n_steps`` of each (``integrated=True``, i.e. EAP-IG) instead of 144+
    forward passes each.

    Args:
        integrated: Use integrated gradients (Hanna et al. 2024 show plain
            attribution patching systematically mis-ranks components whose
            effect is non-linear in the patch, which is most of them). Costs
            more but ranks better; this is the default for that reason.
    """
    from glassbox.analysis.eap import attribution_patching_components

    n_layers, n_heads = session.cfg.n_layers, session.cfg.n_heads
    totals: dict[Component, float] = {}
    used = 0
    for pair in pairs[:n_rank_pairs]:
        scores = attribution_patching_components(
            session, pair.clean, pair.corrupt, pair.correct, pair.wrong,
            include_mlps=include_mlps, integrated=integrated,
        )
        for c, v in scores.items():
            totals[c] = totals.get(c, 0.0) + v
        used += 1
    ranked = sorted(totals.items(), key=lambda kv: kv[1] / max(used, 1), reverse=True)
    return [c for c, _ in ranked]


def greedy_circuit_search(
    session: Session,
    pairs: Sequence[PromptPair],
    *,
    metric: str = "logit_diff",
    ablation: str = "patch",
    pool_size: int = 24,
    max_size: int = 12,
    prune_eps: float = 0.02,
    ranking: list | None = None,
    batch_size: int = 16,
    include_mlps: bool = True,
) -> SearchResult:
    """Greedy forward selection on measured sufficiency, then backward pruning.

    Args:
        pool_size: How many ranked components form the candidate pool. Bounds
            the per-step cost at ``pool_size`` forward passes.
        max_size: Largest circuit to grow to (the path records every size).
        prune_eps: Backward pass drops a component if removing it costs less
            than this much sufficiency.
        ranking: Optional precomputed ranking (else attribution computes one).
        include_mlps: Whether MLPs are ablatable and searchable. Leaving this
            off makes sufficiency scores incomparable with the ones the rest of
            the engine reports — see the module docstring.

    Returns:
        A :class:`SearchResult` whose points trace the greedy path, ending with
        the pruned circuit (recorded as a final extra point if pruning fired).
    """
    evaluator = FaithfulnessEvaluator(
        session, pairs, metric=metric, ablation=ablation,
        batch_size=batch_size, include_mlps=include_mlps,
    )
    if ranking is None:
        ranking = eap_head_ranking(session, pairs, include_mlps=include_mlps)
    pool = [c for c in parse_components(ranking)][:pool_size]

    circuit: set[Component] = set()
    order: list[Component] = []
    points: list[SearchPoint] = []

    for _ in range(max_size):
        best, best_suff = None, -float("inf")
        for c in pool:
            if c in circuit:
                continue
            s = evaluator.sufficiency(circuit | {c})
            if s > best_suff:
                best, best_suff = c, s
        if best is None:
            break
        circuit.add(best)
        order.append(best)
        points.append(
            SearchPoint(
                size=len(circuit),
                circuit=sorted(circuit),
                sufficiency=best_suff,
                necessity=evaluator.necessity(circuit),
            )
        )

    # Backward prune: drop components that no longer pay for themselves.
    pruned = set(circuit)
    base_suff = evaluator.sufficiency(pruned)
    for c in list(order):  # earliest additions first — most likely obsolete
        if len(pruned) <= 1:
            break
        without = pruned - {c}
        s = evaluator.sufficiency(without)
        if s >= base_suff - prune_eps:
            pruned, base_suff = without, s
    if pruned != circuit:
        points.append(
            SearchPoint(
                size=len(pruned),
                circuit=sorted(pruned),
                sufficiency=base_suff,
                necessity=evaluator.necessity(pruned),
            )
        )

    return SearchResult(
        method="greedy",
        metric=metric,
        ablation=ablation,
        n_pairs=evaluator.n_pairs,
        include_mlps=include_mlps,
        points=points,
    )


def topk_path(
    session: Session,
    pairs: Sequence[PromptPair],
    ranking: list,
    *,
    method: str = "topk_eap",
    metric: str = "logit_diff",
    ablation: str = "patch",
    max_size: int = 12,
    batch_size: int = 16,
    include_mlps: bool = True,
) -> SearchResult:
    """Faithfulness path of plain top-k circuits — the baseline to beat."""
    evaluator = FaithfulnessEvaluator(
        session, pairs, metric=metric, ablation=ablation,
        batch_size=batch_size, include_mlps=include_mlps,
    )
    components = parse_components(ranking)
    points = []
    for k in range(1, max_size + 1):
        circuit = set(components[:k])
        points.append(
            SearchPoint(
                size=k,
                circuit=sorted(circuit),
                sufficiency=evaluator.sufficiency(circuit),
                necessity=evaluator.necessity(circuit),
            )
        )
    return SearchResult(
        method=method,
        metric=metric,
        ablation=ablation,
        n_pairs=evaluator.n_pairs,
        include_mlps=include_mlps,
        points=points,
    )
