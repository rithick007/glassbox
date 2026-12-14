"""The agent's state — what it carries between steps, and what we log.

Two design decisions matter for the paper:

1. **Every tool call is recorded as an** :class:`Evidence` **row.** The agent's
   final claim is only admissible if it can be traced to a measurement. The
   evidence log is what lets us compute the *grounding rate*: the fraction of
   the agent's asserted circuit that it actually tested, versus asserted from
   the model's prior about GPT-2.

2. **The budget is explicit and in the state.** Compute is the honest cost axis
   of an interpretability agent: a method that finds the circuit in 400 forward
   passes is not comparable to one that brute-forces 144 × 12. Every tool
   declares its cost in forward passes so runs are comparable to the
   non-agentic baselines in ``analysis/search.py``.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Sequence, TypedDict

from langchain_core.messages import BaseMessage


@dataclass
class Evidence:
    """One measurement the agent performed, with what it cost.

    Attributes:
        step: Monotonic index — the order the agent did things in.
        tool: Name of the engine operation invoked.
        args: Arguments the agent chose (its experimental design choices).
        summary: Short human/LLM-readable result — this is what goes back into
            the agent's context, not the raw tensors.
        forward_passes: Cost in model forward passes, so runs are comparable.
    """

    step: int
    tool: str
    args: dict[str, Any]
    summary: str
    forward_passes: int = 0

    def as_dict(self) -> dict:
        return {
            "step": self.step,
            "tool": self.tool,
            "args": self.args,
            "summary": self.summary,
            "forward_passes": self.forward_passes,
        }


@dataclass
class AgentConfig:
    """Knobs for one discovery run.

    Args:
        model: Claude model id driving the agent.
        task: Which task distribution to discover a circuit for (``"ioi"``).
        max_steps: Hard cap on agent turns (each turn may call several tools).
        max_forward_passes: Compute budget. The agent is told what remains, so
            it paces itself rather than being cut off mid-experiment.
        target_sufficiency: The agent may stop early once its measured
            sufficiency on the *train* split clears this.
        n_train_pairs / n_heldout_pairs: Prompt-distribution splits. The agent
            only ever sees the train split; scoring happens on held-out.
        blind: Ablation condition — hide every measurement tool. The agent must
            answer from priors + observational tools alone. This is the control
            that makes the hallucination-rate number meaningful.
        include_mlps: Whether MLPs are ablatable and proposable. Leaving this
            on is the honest default; turning it off reproduces the head-only
            convention of prior work and inflates sufficiency accordingly.
        seed: Prompt-set seed, so a run is reproducible.
    """

    # provider="auto" picks whichever API key is set (see agent/llm.py);
    # model=None takes that provider's default. Both are recorded in the
    # results JSON, because "an LLM agent found this" is not a reportable
    # claim without naming the model.
    provider: str = "auto"
    model: str | None = None
    task: str = "ioi"
    max_steps: int = 24
    max_forward_passes: int = 4000
    target_sufficiency: float = 0.90
    n_train_pairs: int = 16
    n_heldout_pairs: int = 32
    blind: bool = False
    include_mlps: bool = True
    seed: int = 0
    verbose: bool = True


class DiscoveryState(TypedDict, total=False):
    """LangGraph state for a circuit-discovery run.

    ``messages`` accumulates (LangGraph appends via the ``operator.add``
    reducer); everything else is overwritten by whichever node last wrote it.
    """

    messages: Annotated[Sequence[BaseMessage], operator.add]
    evidence: list[Evidence]
    step: int
    forward_passes_used: int
    hypothesis: str
    circuit: list[tuple[int, int]]
    rationale: str
    submitted: bool
    stop_reason: str


def new_state() -> DiscoveryState:
    """A fresh run state (the graph fills in ``messages``)."""
    return DiscoveryState(
        messages=[],
        evidence=[],
        step=0,
        forward_passes_used=0,
        hypothesis="",
        circuit=[],
        rationale="",
        submitted=False,
        stop_reason="",
    )


@dataclass
class RunResult:
    """Everything one agent run produced, ready to serialise for the paper."""

    config: AgentConfig
    circuit: list[tuple[int, int]]
    hypothesis: str
    rationale: str
    stop_reason: str
    steps: int
    forward_passes: int
    evidence: list[Evidence] = field(default_factory=list)
    # Filled in by eval.py — the agent never sees these.
    heldout_sufficiency: float = float("nan")
    heldout_necessity: float = float("nan")

    def as_dict(self) -> dict:
        return {
            # provider + model together, since "gemini-2.5-flash" and
            # "claude-opus-5" are not interchangeable evidence about what an
            # LLM agent can discover, and a run that does not say which one it
            # was cannot be cited.
            "provider": self.config.provider,
            "model": self.config.model,
            "task": self.config.task,
            "blind": self.config.blind,
            "seed": self.config.seed,
            "circuit": [list(h) for h in self.circuit],
            "hypothesis": self.hypothesis,
            "rationale": self.rationale,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "forward_passes": self.forward_passes,
            "heldout_sufficiency": self.heldout_sufficiency,
            "heldout_necessity": self.heldout_necessity,
            "evidence": [e.as_dict() for e in self.evidence],
        }
