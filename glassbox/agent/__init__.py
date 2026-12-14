"""Agentic layer — an LLM agent that *does* mechanistic interpretability.

Why this exists
---------------
Everything below ``glassbox/analysis/`` is an *instrument*: it answers a
question a human already knew to ask ("is this 3-head set faithful?"). The
open problem in the field is the step before that — *forming* the hypothesis,
choosing the next experiment, and knowing when to stop. That step is currently
done by a graduate student with a notebook.

This package makes it an agent. A Claude-driven LangGraph state machine drives
the Glass Box engine as a tool surface: it proposes a circuit hypothesis, picks
an experiment, reads the numbers, revises, and stops when measured faithfulness
clears a threshold or its budget runs out.

The research point is not "an agent can call tools". It is the **grounding
gate**: the agent's final answer is scored automatically by
``batch_circuit_faithfulness`` on a *held-out* prompt split it never saw, and
compared against the human-derived IOI circuit. That turns a free-text
mechanistic claim into a number, which in turn lets us measure something nobody
reports: how often an LLM asserts a circuit that does not survive measurement.
Running the same agent with the measurement tools removed (``--blind``) gives
the control condition.

Modules:
    ``tools``  — the engine exposed as LangChain tools (the agent's hands)
    ``state``  — the LangGraph state: hypothesis, evidence log, budget
    ``graph``  — the hypothesise → experiment → measure → revise loop
    ``eval``   — scoring an agent run against ground truth + baselines
"""

from glassbox.agent.state import AgentConfig, DiscoveryState, Evidence

__all__ = ["AgentConfig", "DiscoveryState", "Evidence"]
