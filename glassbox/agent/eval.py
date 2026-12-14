"""Scoring an agent run — the part that makes this a benchmark, not a demo.

An interpretability agent that reports "I found the circuit" is worth nothing
on its own; the same sentence is producible by a model that memorised Wang et
al. 2022. This module makes the claim falsifiable along four axes:

1. **Held-out faithfulness.** The agent's circuit is scored with
   ``batch_circuit_faithfulness`` on a prompt split generated with a different
   seed, which was never exposed as a tool. This is the primary number.
2. **Agreement with the human circuit.** Precision / recall / F1 of the
   agent's head set against the published IOI circuit. Deliberately *not* the
   headline: a circuit can be faithful without matching the human's, and the
   interesting cases are exactly where those two diverge.
3. **Grounding rate.** The fraction of the submitted heads that ever appeared
   in a measurement the agent actually ran. A head asserted but never tested
   is a mechanistic hallucination. Pairing this with the ``blind`` control run
   gives the number nobody currently reports: how much of an LLM's
   interpretability output survives being forced to measure.
4. **Compute.** Forward passes spent, so the agent sits on the same axis as
   the non-agentic baselines it is compared against.

Baselines it is scored against, all on the same held-out split: greedy
faithfulness-guided search (``analysis/search.py``), top-k EAP, the published
human circuit, and a random head set of matched size — the last one exists to
show the metric is not trivially satisfiable.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from glassbox.agent.state import RunResult
from glassbox.analysis.faithfulness import batch_circuit_faithfulness
from glassbox.analysis.search import eap_head_ranking, greedy_circuit_search
from glassbox.session import Session
from glassbox.analysis.components import label, parse_components
from glassbox.tasks import generate_pairs, get_task
from glassbox.tasks.base import PromptPair

# The IOI circuit of Wang et al. 2022 in GPT-2 small, by functional group.
# Used as the reference set for agreement scoring — a reference, not a target.
IOI_NAME_MOVERS: list[tuple[int, int]] = [(9, 9), (9, 6), (10, 0)]
IOI_FULL: list[tuple[int, int]] = [
    (9, 9), (9, 6), (10, 0), (10, 10), (10, 6), (10, 2), (10, 1), (11, 2), (9, 7),
    (9, 0), (11, 9),                     # name movers + backups
    (10, 7), (11, 10),                   # negative name movers
    (7, 3), (7, 9), (8, 6), (8, 10),     # S-inhibition
    (5, 5), (5, 8), (5, 9), (6, 9),      # induction
    (0, 1), (0, 10), (3, 0),             # duplicate token
    (2, 2), (4, 11),                     # previous token
]

# Evidence rows that count as "the agent actually measured this head".
GROUNDING_TOOLS = {"score_circuit", "exact_head_patching", "ablate", "attribution_ranking"}

# Held-out prompts use a large seed offset so they can never collide with the
# agent's train split, whatever seed the run used.
HELDOUT_SEED_OFFSET = 10_000


@dataclass
class CircuitScore:
    """One circuit, scored on the held-out split and against the reference."""

    name: str
    circuit: list[tuple[int, int]]
    size: int
    sufficiency: float
    necessity: float
    sufficiency_ci: tuple[float, float]
    necessity_ci: tuple[float, float]
    precision: float
    recall: float
    f1: float
    forward_passes: int = 0
    grounding_rate: float = float("nan")

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "circuit": [list(h) for h in self.circuit],
            "size": self.size,
            "sufficiency": self.sufficiency,
            "necessity": self.necessity,
            "sufficiency_ci": list(self.sufficiency_ci),
            "necessity_ci": list(self.necessity_ci),
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "forward_passes": self.forward_passes,
            "grounding_rate": self.grounding_rate,
        }

    def summary(self, with_agreement: bool = True) -> str:
        agreement = f"F1={self.f1:.2f} " if with_agreement else ""
        return (
            f"{self.name:<18} k={self.size:<3} "
            f"suff={self.sufficiency:+.3f} nec={self.necessity:+.3f} "
            f"{agreement}passes={self.forward_passes}"
        )


def heldout_pairs(
    session: Session, n: int = 32, seed: int = 0, task: str = "ioi"
) -> list[PromptPair]:
    """The evaluation split. Never exposed to the agent as a tool."""
    return generate_pairs(session, task, n, seed=seed + HELDOUT_SEED_OFFSET)


def agreement(
    circuit: list[tuple[int, int]], reference: list[tuple[int, int]]
) -> tuple[float, float, float]:
    """Precision, recall, F1 of a head set against a reference head set."""
    pred, ref = set(circuit), set(reference)
    if not pred or not ref:
        return 0.0, 0.0, 0.0
    hits = len(pred & ref)
    p = hits / len(pred)
    r = hits / len(ref)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def grounding_rate(result: RunResult) -> float:
    """Fraction of submitted heads that appear in a measurement the agent ran.

    A head the agent never touched with a causal tool is asserted, not found.
    In the ``blind`` condition this is 0 by construction — which is the point.
    """
    if not result.circuit:
        return float("nan")
    tested: set[tuple[int, int]] = set()
    exact_sweep = False
    for ev in result.evidence:
        if ev.tool in ("score_circuit", "ablate"):
            tested.update(tuple(h) for h in ev.args.get("heads", []))
        elif ev.tool == "exact_head_patching":
            # An exact sweep intervenes on every head individually, so it does
            # count as having causally tested each one. Attribution ranking
            # does not: it is a first-order approximation, i.e. triage.
            exact_sweep = True
    if exact_sweep:
        tested |= set(result.circuit)
    return len(set(result.circuit) & tested) / len(result.circuit)


def score_circuit_on_heldout(
    session: Session,
    pairs: list[PromptPair],
    circuit: list,
    name: str,
    *,
    metric: str = "logit_diff",
    ablation: str = "patch",
    reference: list | None = None,
    forward_passes: int = 0,
) -> CircuitScore:
    """Score one circuit on the held-out split and against the reference set.

    ``reference=None`` is a legitimate state, not a missing value: it means the
    task has no published circuit, so agreement is simply unavailable and the
    result stands on measured faithfulness alone. Agreement then scores 0, and
    :class:`Comparison` records ``has_reference=False`` so the printed table
    omits the column rather than showing a zero that reads as "the agent found
    nothing".
    """
    circuit = parse_components(circuit) if circuit else []
    reference = parse_components(reference) if reference else []
    if not circuit:
        return CircuitScore(
            name=name, circuit=[], size=0,
            sufficiency=float("nan"), necessity=float("nan"),
            sufficiency_ci=(float("nan"), float("nan")),
            necessity_ci=(float("nan"), float("nan")),
            precision=0.0, recall=0.0, f1=0.0, forward_passes=forward_passes,
        )
    r = batch_circuit_faithfulness(
        session, pairs, circuit, metric=metric, ablation=ablation
    )
    p, rec, f1 = agreement(circuit, reference)
    return CircuitScore(
        name=name,
        circuit=list(circuit),
        size=len(circuit),
        sufficiency=r.sufficiency,
        necessity=r.necessity,
        sufficiency_ci=r.sufficiency_ci,
        necessity_ci=r.necessity_ci,
        precision=p,
        recall=rec,
        f1=f1,
        forward_passes=forward_passes,
    )


@dataclass
class Comparison:
    """An agent run scored alongside every baseline, on identical prompts."""

    agent: CircuitScore
    baselines: list[CircuitScore] = field(default_factory=list)
    metric: str = "logit_diff"
    ablation: str = "patch"
    n_heldout: int = 0
    task: str = "ioi"
    # False when the task has no published circuit to compare against. An F1 of
    # 0.00 against an empty reference means "no reference exists", not "the
    # agent matched nothing" — printing it would misreport a good result.
    has_reference: bool = True

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "metric": self.metric,
            "ablation": self.ablation,
            "n_heldout": self.n_heldout,
            "has_reference": self.has_reference,
            "agent": self.agent.as_dict(),
            "baselines": [b.as_dict() for b in self.baselines],
        }

    def table(self) -> str:
        rows = [
            s.summary(with_agreement=self.has_reference)
            for s in [self.agent, *self.baselines]
        ]
        note = "" if self.has_reference else (
            "\n(no published circuit for this task — agreement is unavailable, "
            "so the result rests on measured faithfulness alone)"
        )
        header = (
            f"held-out n={self.n_heldout}, task={self.task}, metric={self.metric}, "
            f"ablation={self.ablation}{note}\n" + "-" * 72
        )
        return header + "\n" + "\n".join(rows)


def evaluate_run(
    session: Session,
    result: RunResult,
    *,
    metric: str = "logit_diff",
    ablation: str = "patch",
    n_heldout: int = 32,
    with_baselines: bool = True,
    reference: list[tuple[int, int]] | None = None,
) -> Comparison:
    """Score an agent run on held-out prompts against every baseline.

    Baselines are matched to the agent's circuit size wherever that is
    meaningful, so the comparison is at equal budget of *heads* — the axis the
    agent controls — rather than at whatever size each method happens to
    prefer.
    """
    task_name = result.config.task
    reference = reference or get_task(task_name).reference_circuit(session.model_name)
    pairs = heldout_pairs(session, n_heldout, seed=result.config.seed, task=task_name)
    k = max(1, len(result.circuit) or 3)

    agent_score = score_circuit_on_heldout(
        session, pairs, result.circuit, "agent",
        metric=metric, ablation=ablation, reference=reference,
        forward_passes=result.forward_passes,
    )
    agent_score.grounding_rate = grounding_rate(result)
    result.heldout_sufficiency = agent_score.sufficiency
    result.heldout_necessity = agent_score.necessity

    baselines: list[CircuitScore] = []
    if with_baselines:
        train = generate_pairs(
            session, task_name, result.config.n_train_pairs, seed=result.config.seed
        )

        ranking = eap_head_ranking(session, train)
        baselines.append(
            score_circuit_on_heldout(
                session, pairs, ranking[:k], f"topk_eap(k={k})",
                metric=metric, ablation=ablation, reference=reference,
                forward_passes=2 * min(8, len(train)),
            )
        )

        greedy = greedy_circuit_search(
            session, train, metric=metric, ablation=ablation,
            max_size=k, ranking=ranking,
        )
        if greedy.points:
            best = min(greedy.points, key=lambda p: abs(p.size - k))
            # Greedy evaluates pool_size candidates per step, each ~5 passes.
            cost = 24 * k * 5
            baselines.append(
                score_circuit_on_heldout(
                    session, pairs, best.circuit, f"greedy(k={best.size})",
                    metric=metric, ablation=ablation, reference=reference,
                    forward_passes=cost,
                )
            )

        if reference:
            baselines.append(
                score_circuit_on_heldout(
                    session, pairs, reference, "literature_circuit",
                    metric=metric, ablation=ablation, reference=reference,
                )
            )
            if task_name == "ioi":
                baselines.append(
                    score_circuit_on_heldout(
                        session, pairs, IOI_NAME_MOVERS, "human_name_movers",
                        metric=metric, ablation=ablation, reference=reference,
                    )
                )

        rng = random.Random(result.config.seed)
        n_layers, n_heads = session.cfg.n_layers, session.cfg.n_heads
        rand = rng.sample(
            [(l, h) for l in range(n_layers) for h in range(n_heads)], k
        )
        baselines.append(
            score_circuit_on_heldout(
                session, pairs, rand, f"random(k={k})",
                metric=metric, ablation=ablation, reference=reference,
            )
        )

    return Comparison(
        agent=agent_score, baselines=baselines,
        metric=metric, ablation=ablation, n_heldout=len(pairs),
        task=task_name, has_reference=bool(reference),
    )
