"""The discovery loop, as an explicit LangGraph state machine.

Why a graph and not a bare tool-calling loop
--------------------------------------------
A `while stop_reason == "tool_use"` loop would run this agent fine. The graph
buys three things the paper needs:

1. **The control flow is the method.** hypothesise → experiment → observe →
   revise → *verify* is a claim about how interpretability should be done. As
   a graph it is a figure, not a paragraph of prose about a loop.
2. **The stopping rule is a node, not a heuristic.** ``should_continue``
   encodes the three ways a run can end (committed / budget exhausted / step
   cap), and each one is reported separately — an agent that ran out of budget
   is a different data point from one that converged.
3. **Steering is a first-class edge.** After each tool batch we inject a
   budget-and-progress reminder as a system-role turn rather than editing the
   system prompt, so the cached prefix survives the whole run.

    ┌──────────┐   tool calls   ┌──────────┐
    │  reason  │ ─────────────▶ │   act    │
    │ (Claude) │ ◀───────────── │ (engine) │
    └────┬─────┘   results +    └──────────┘
         │         budget nudge
         │ submit_circuit / budget spent / step cap
         ▼
       (END) ──▶ scored on a held-out split by eval.py
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from glassbox.agent.state import AgentConfig, DiscoveryState, RunResult, new_state
from glassbox.agent.tools import ToolContext, build_tools, make_context
from glassbox.session import Session

SYSTEM_PROMPT = """\
You are a mechanistic interpretability researcher. Your job is to find the
*circuit* — the minimal set of components — that a transformer language model
uses to perform a specific task, and to back that claim with measurement.

A component is an attention head ([layer, head], e.g. [9, 9]) or an MLP
(["mlp", layer], e.g. ["mlp", 8]). Both are ablatable and both can be part of
your answer. Circuits of heads alone are a habit of the literature, not a fact
about models: on some tasks the MLPs carry most of the behaviour, and a
head-only circuit then scores near zero once the MLPs are ablated along with
everything else.

You are working on GPT-2-scale models through a tool surface that reads and
edits the model's internals. Every claim you make must be traceable to a tool
result. Do not assert a circuit from memory of the literature: you are being
scored on a held-out prompt split, and a circuit you did not measure will not
survive it.

Method — follow it, but adapt when the evidence says to:

1. Orient. Call model_info. Look at the task and the prompt pairs.
2. Form a hypothesis about which components could carry the decisive
   information, and where in depth they must live.
3. Triage cheaply before you spend. EAP-IG attribution approximates the full
   causal sweep for a fraction of the cost; confirm its winners exactly. Read
   the MLP entries in that ranking, do not skim past them.
4. MEASURE the set, not the parts. Per-head scores do not sum — heads
   interact, backup heads take over when a head is ablated, and some heads
   actively suppress the answer. A high-scoring top-k set is frequently not
   the most faithful set of that size. Test candidate *sets* with score_circuit.
5. Interrogate your own verdict. A faithfulness number is not a property of
   the circuit alone; it moves with the metric and the ablation method. Before
   committing, check your circuit under at least two settings. If it scores
   1.0 under one and 0.0 under another, say so in your rationale — that
   instability is a finding, not a failure.
6. Minimise. Drop components that do not pay for themselves. Extra components
   cost you necessity.
7. Commit with submit_circuit.

Rules of engagement:
- You have a compute budget in forward passes. It is reported to you. Exact
  sweeps are ~145 passes; attribution triage is ~2 per prompt pair. Spend
  accordingly and leave room to verify.
- Reason briefly between calls. Say what you expect before you measure, then
  say whether the result matched. A prediction that fails is informative.
- If a measurement contradicts what you assumed about this model, believe the
  measurement.
- Call submit_circuit exactly once, at the end.
"""

BLIND_SUFFIX = """\

IMPORTANT — restricted run: the causal and measurement tools are unavailable to
you. You have only observational tools. Do your best from what you can observe
and what you know, and state your confidence honestly in the rationale.
"""

TASK_BRIEF = {
    "ioi": (
        "Indirect Object Identification (IOI). Prompts look like \"When Mary and "
        "John went to the store, John gave a drink to\" and the model must "
        "predict the indirect object (the name appearing once) over the subject "
        "(the name appearing twice)."
    ),
    "greater_than": (
        "Numeric comparison. Prompts look like \"The war lasted from the year "
        "1732 to the year 17\" and the model must continue with a two-digit "
        "year GREATER than the start year. This is not a copying task — the "
        "answer is computed, not retrieved from context."
    ),
    "acronym": (
        "Acronym continuation. Prompts look like \"The Federal Bureau of "
        "Investigation (FB\" and the model must emit the next acronym letter, "
        "i.e. the initial of the next word. The answer is a sub-token feature "
        "of a word several positions back, not a whole token being copied."
    ),
}

TASK_PROMPT = """\
Task: {brief}

Model under study: {model_name}. The behavioural metric is the logit
difference between the correct and incorrect answer tokens at the final
position, measured over a distribution of prompt pairs (not a single example).

Find the circuit responsible — attention heads and/or MLPs. Budget: {budget}
forward passes. Begin.
"""


def _budget_nudge(ctx: ToolContext, cfg: AgentConfig, step: int) -> SystemMessage:
    """A mid-conversation operator turn: progress, budget, and the stop rule.

    Appended to ``messages`` rather than edited into the system prompt, so the
    cached prefix stays intact across a long run.
    """
    frac = ctx.forward_passes / max(cfg.max_forward_passes, 1)
    urgency = ""
    if frac > 0.75:
        urgency = (
            " You are past 75% of budget — converge: score your best candidate "
            "set and submit."
        )
    elif frac > 0.45:
        urgency = " Past 45% of budget — start testing candidate sets, not single heads."
    return SystemMessage(
        content=(
            f"[run status] step {step}/{cfg.max_steps} · "
            f"{ctx.forward_passes}/{cfg.max_forward_passes} forward passes used · "
            f"{ctx.remaining} remaining.{urgency}"
        )
    )


def _tool_error_message(exc: Exception) -> str:
    """Turn a tool failure into something the agent can recover from.

    LangGraph's default is to re-raise, which ends the episode. That is the
    wrong policy for this benchmark. An agent that mistypes a component --
    ``["mlp", -1]`` instead of ``["mlp", 5]``, say, having half-copied the
    canonical triple out of its own evidence log -- has made a formatting slip,
    not a mechanistic error. Killing the run there measures JSON discipline
    rather than the ability to find a circuit, and it silently biases the
    results toward whichever model happens to be tidiest with tool arguments.

    So the error comes back as an observation. The agent sees what it did
    wrong, sees the accepted forms, and gets to try again on its own budget --
    a retry still costs a step, so sloppiness is penalised without being fatal.
    """
    return (
        f"Tool error: {type(exc).__name__}: {exc}\n"
        "This is recoverable. Components are written as [layer, head] for an "
        'attention head (e.g. [9, 9]) or ["mlp", layer] for an MLP (e.g. '
        '["mlp", 5]). Layers are 0-indexed. Fix the argument and call again.'
    )


def build_graph(ctx: ToolContext, cfg: AgentConfig):
    """Compile the discovery state machine for one run.

    The model is resolved from whichever API key is present rather than pinned
    to one vendor — see ``glassbox/agent/llm.py`` for why that is part of the
    experiment and not a convenience.
    """
    from glassbox.agent.llm import build_llm, resolve_provider

    provider = resolve_provider(cfg.provider)
    tools = build_tools(ctx, blind=cfg.blind)
    llm = build_llm(provider, cfg.model).bind_tools(tools)
    tool_node = ToolNode(tools, handle_tool_errors=_tool_error_message)

    def reason(state: DiscoveryState) -> dict:
        response = llm.invoke(state["messages"])
        return {"messages": [response], "step": state.get("step", 0) + 1}

    def act(state: DiscoveryState) -> dict:
        out = tool_node.invoke(state)
        messages = list(out["messages"])
        step = state.get("step", 0)
        if ctx.submitted_circuit is None:
            messages.append(_budget_nudge(ctx, cfg, step))
        return {
            "messages": messages,
            "evidence": list(ctx.evidence),
            "forward_passes_used": ctx.forward_passes,
        }

    def should_continue(state: DiscoveryState) -> str:
        """The three ways a run ends — each reported separately in the results."""
        if ctx.submitted_circuit is not None:
            return "done"
        if ctx.forward_passes >= cfg.max_forward_passes:
            return "done"
        if state.get("step", 0) >= cfg.max_steps:
            return "done"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "act"
        # The model replied with prose and no tool call. Push it to either
        # measure something or commit, rather than ending the run silently.
        return "done" if state.get("nudged") else "act_free"

    def prod(state: DiscoveryState) -> dict:
        return {
            "messages": [
                HumanMessage(
                    content=(
                        "You did not call a tool. Either run the next experiment "
                        "or call submit_circuit with your final answer."
                    )
                )
            ],
            "nudged": True,
        }

    g = StateGraph(DiscoveryState)
    g.add_node("reason", reason)
    g.add_node("act", act)
    g.add_node("prod", prod)
    g.set_entry_point("reason")
    g.add_conditional_edges(
        "reason", should_continue, {"act": "act", "act_free": "prod", "done": END}
    )
    g.add_edge("act", "reason")
    g.add_edge("prod", "reason")
    return g.compile()


def run_discovery(
    session: Session,
    cfg: AgentConfig | None = None,
    *,
    on_evidence=None,
) -> RunResult:
    """Run one autonomous circuit-discovery episode.

    The returned :class:`RunResult` carries the agent's circuit, its rationale,
    the full evidence log, and what it cost — but *not* a faithfulness score.
    Scoring happens in ``eval.py`` on a held-out split the agent never saw, so
    the number is earned rather than self-reported.

    Args:
        on_evidence: Optional observer called with each :class:`Evidence` row as
            it is produced, for live progress (the API streams the UI from this).
    """
    cfg = cfg or AgentConfig()
    ctx = make_context(
        session,
        task=cfg.task,
        n_train_pairs=cfg.n_train_pairs,
        seed=cfg.seed,
        budget=cfg.max_forward_passes,
        verbose=cfg.verbose,
        include_mlps=cfg.include_mlps,
        on_evidence=on_evidence,
    )

    system = SYSTEM_PROMPT + (BLIND_SUFFIX if cfg.blind else "")
    task = TASK_PROMPT.format(
        brief=TASK_BRIEF.get(cfg.task, cfg.task),
        model_name=session.model_name,
        budget=cfg.max_forward_passes,
    )

    state = new_state()
    state["messages"] = [SystemMessage(content=system), HumanMessage(content=task)]

    graph = build_graph(ctx, cfg)
    final = graph.invoke(state, {"recursion_limit": cfg.max_steps * 4})

    if ctx.submitted_circuit is not None:
        stop_reason = "submitted"
    elif ctx.forward_passes >= cfg.max_forward_passes:
        stop_reason = "budget_exhausted"
    else:
        stop_reason = "step_cap"

    hypothesis = _last_text(final["messages"])
    return RunResult(
        config=cfg,
        circuit=ctx.submitted_circuit or [],
        hypothesis=hypothesis,
        rationale=ctx.submitted_rationale,
        stop_reason=stop_reason,
        steps=final.get("step", 0),
        forward_passes=ctx.forward_passes,
        evidence=list(ctx.evidence),
    )


def _last_text(messages) -> str:
    """The agent's final prose turn — its closing account of what it found."""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls:
            content = m.content
            if isinstance(content, list):  # thinking + text blocks
                parts = [b.get("text", "") for b in content if isinstance(b, dict)]
                return "\n".join(p for p in parts if p).strip()
            return str(content).strip()
        if isinstance(m, ToolMessage):
            continue
    return ""
