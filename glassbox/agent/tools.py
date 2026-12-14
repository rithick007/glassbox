"""The engine, exposed as an agent tool surface.

Design rules
------------
* **Tools return prose, not tensors.** The agent reasons over summaries
  ("top heads: L9H9 0.34, L10H0 0.21, ..."), never raw ``[12, 12]`` arrays.
  This keeps context small and forces the agent to ask follow-up questions
  rather than pattern-match a dumped matrix.
* **Every tool declares its cost** in forward passes and charges the run
  budget, so an agent run is directly comparable to the greedy search in
  ``analysis/search.py`` on the axis that actually matters on a laptop.
* **Tools are split into two families.** *Observational* tools (attention,
  logit lens, DLA) describe the model; *measurement* tools (patching,
  ablation, faithfulness) intervene on it. The ``blind`` condition removes the
  second family — that is the control run that tells us how much of the
  agent's answer came from measurement and how much from its prior about
  GPT-2, which is the headline result.
* **Prompts are split.** The agent works on the train split only. The held-out
  split is never exposed as a tool, so it cannot be optimised against.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
from langchain_core.tools import StructuredTool

from glassbox.analysis.ablation import ablate_heads
from glassbox.analysis.attribution import explain_token
from glassbox.analysis.components import Component, label, parse_components, validate
from glassbox.analysis.eap import attribution_patching_components
from glassbox.analysis.faithfulness import batch_circuit_faithfulness
from glassbox.analysis.logit_lens import logit_lens
from glassbox.analysis.patching import activation_patching_heads
from glassbox.agent.state import Evidence
from glassbox.session import Session
from glassbox.tasks import generate_pairs, get_task, screen_task
from glassbox.tasks.base import PromptPair

# Cost model, in forward passes. Rough but honest and consistent — the point is
# that a budget of 4000 means something comparable across methods.
COST_EAP_PER_PAIR = 2  # one forward + one backward, counted as two
COST_EXACT_HEAD_SWEEP = 145  # 144 heads + the clean/corrupt reference runs
COST_FAITHFULNESS_PER_BATCH = 5  # clean, corrupt, circuit-only, minus, reference
COST_CHEAP = 1


@dataclass
class ToolContext:
    """Shared state the tools read and write.

    The agent never touches this directly — it exists so every tool can charge
    the budget and append to the evidence log without threading arguments
    through LangChain's tool signature.
    """

    session: Session
    train_pairs: list[PromptPair]
    task: str = "ioi"
    include_mlps: bool = True
    evidence: list[Evidence] = field(default_factory=list)
    forward_passes: int = 0
    step: int = 0
    budget: int = 4000
    submitted_circuit: list[tuple[int, int]] | None = None
    submitted_rationale: str = ""
    verbose: bool = True
    # Called after every tool call. The UI uses this to stream the evidence log
    # live — watching the agent measure and change its mind is the demo, and it
    # is lost if you only see the final answer.
    on_evidence: Callable[[Evidence], None] | None = None

    def record(self, tool: str, args: dict, summary: str, cost: int) -> None:
        self.step += 1
        self.forward_passes += cost
        ev = Evidence(
            step=self.step, tool=tool, args=args, summary=summary, forward_passes=cost
        )
        self.evidence.append(ev)
        if self.verbose:
            print(f"  [{self.step:2d}] {tool}({_fmt_args(args)}) -> {summary.splitlines()[0][:110]}")
        if self.on_evidence is not None:
            try:
                self.on_evidence(ev)
            except Exception:
                pass  # a broken observer must never kill an experiment

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.forward_passes)


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items() if v is not None)[:80]


def _parse_heads(components) -> list[Component]:
    """Accept what an LLM emits as JSON and return canonical components.

    ``[[9, 9]]`` is an attention head; ``["mlp", 5]`` is an MLP. Both shapes
    are accepted because the agent must be able to propose either — a circuit
    language that cannot name an MLP guarantees head-only circuits, and
    head-only sufficiency scores are an artifact of what was left un-ablated.
    """
    return parse_components(components)


def _validate_heads(ctx: ToolContext, components: list[Component]) -> None:
    validate(ctx.session.cfg, components)


# ---------------------------------------------------------------------------
# Observational tools — describe the model, never intervene.
# ---------------------------------------------------------------------------


def _make_observational(ctx: ToolContext) -> list[StructuredTool]:
    def model_info() -> str:
        """Architecture of the model under study and the task being explained.

        Call this first. Returns layer/head counts and two example prompt pairs
        from the task distribution so you know what behaviour you are
        explaining.
        """
        cfg = ctx.session.cfg
        examples = "\n".join(
            f"  clean:   {p.clean!r}\n  corrupt: {p.corrupt!r}\n"
            f"  answer:  {p.correct!r} (over {p.wrong!r})"
            for p in ctx.train_pairs[:2]
        )
        summary = (
            f"model={ctx.session.model_name} layers={cfg.n_layers} heads/layer="
            f"{cfg.n_heads} d_model={cfg.d_model}\n"
            f"train prompt pairs available: {len(ctx.train_pairs)}\n"
            f"budget remaining: {ctx.remaining} forward passes\n"
            f"Example pairs:\n{examples}"
        )
        ctx.record("model_info", {}, f"{cfg.n_layers}L x {cfg.n_heads}H", COST_CHEAP)
        return summary

    def logit_lens_trajectory(pair_index: int = 0) -> str:
        """Decode the residual stream at every layer to see when the answer forms.

        Observational: tells you *where in depth* the prediction crystallises,
        which bounds where a causal circuit must live. It does not tell you
        which components caused it.

        Args:
            pair_index: Which train prompt pair to inspect.
        """
        pair = ctx.train_pairs[pair_index % len(ctx.train_pairs)]
        r = logit_lens(ctx.session, pair.clean, target=pair.correct, top_k=1)
        rows = [
            f"  {l.label}: rank={l.target_rank} p={l.target_prob:.4f} top={l.top_tokens[0]!r}"
            for l in r.layers
        ]
        summary = f"logit lens for {pair.correct!r}:\n" + "\n".join(rows)
        ctx.record("logit_lens_trajectory", {"pair_index": pair_index},
                   f"target reaches rank {r.layers[-1].target_rank}", COST_CHEAP)
        return summary

    def token_attribution(pair_index: int = 0, top_k: int = 8) -> str:
        """Direct Logit Attribution: which components write the answer's logit.

        Decomposes the predicted token's logit into exact per-head and per-MLP
        contributions. Observational (no intervention), but exact — a strong
        prior for which heads to test causally. Negative contributors are real
        and worth noticing.

        Args:
            pair_index: Which train prompt pair to inspect.
            top_k: How many contributors to return.
        """
        pair = ctx.train_pairs[pair_index % len(ctx.train_pairs)]
        r = explain_token(ctx.session, pair.clean, token=pair.correct, top_k=top_k)
        rows = [f"  {c.label}: {c.value:+.3f}" for c in r.contributions]
        summary = (
            f"DLA for {r.predicted_token!r} (p={r.predicted_prob:.3f}):\n" + "\n".join(rows)
        )
        ctx.record("token_attribution", {"pair_index": pair_index, "top_k": top_k},
                   f"top contributor {r.contributions[0].label}", COST_CHEAP)
        return summary

    return [
        StructuredTool.from_function(model_info),
        StructuredTool.from_function(logit_lens_trajectory),
        StructuredTool.from_function(token_attribution),
    ]


# ---------------------------------------------------------------------------
# Measurement tools — intervene causally. Removed in the `blind` condition.
# ---------------------------------------------------------------------------


def _make_measurement(ctx: ToolContext) -> list[StructuredTool]:
    def attribution_ranking(n_pairs: int = 4, top_k: int = 15) -> str:
        """Rank every component (attention heads AND MLPs) by attribution.

        Uses EAP-IG: gradients averaged along the corrupt->clean path, which
        approximates the full causal sweep for a fraction of the cost and ranks
        better than plain attribution patching. Use this first to narrow the
        search space, then confirm the winners with `exact_head_patching`.
        Scores are normalised as a fraction of the clean-corrupt behaviour gap.

        MLPs appear in this ranking as `L5MLP`. Do not ignore them: on some
        tasks the MLPs carry most of the behaviour, and a circuit of heads
        alone will score near zero once MLPs are ablated with everything else.

        Args:
            n_pairs: Prompt pairs to average over (more = less noisy, costs more).
            top_k: How many ranked components to return.
        """
        n_pairs = max(1, min(n_pairs, len(ctx.train_pairs)))
        totals: dict = {}
        for pair in ctx.train_pairs[:n_pairs]:
            scores = attribution_patching_components(
                ctx.session, pair.clean, pair.corrupt, pair.correct, pair.wrong,
                include_mlps=ctx.include_mlps, integrated=True,
            )
            for c, v in scores.items():
                totals[c] = totals.get(c, 0.0) + v
        flat = sorted(
            ((c, v / n_pairs) for c, v in totals.items()), key=lambda x: x[1], reverse=True
        )
        top, bottom = flat[:top_k], flat[-3:]
        rows = "\n".join(f"  {label(c)}: {s:+.3f}" for c, s in top)
        neg = ", ".join(f"{label(c)} {s:+.3f}" for c, s in bottom)
        summary = (
            f"EAP-IG attribution, mean over {n_pairs} pairs — top {top_k} components:\n"
            f"{rows}\nMost negative (these SUPPRESS the answer): {neg}\n"
            "Note: this is still an approximation. Confirm with exact_head_patching "
            "or score_circuit."
        )
        ctx.record("attribution_ranking", {"n_pairs": n_pairs, "top_k": top_k},
                   f"top component {label(top[0][0])} at {top[0][1]:+.3f}",
                   COST_EAP_PER_PAIR * 6 * n_pairs)
        return summary

    def exact_head_patching(pair_index: int = 0, top_k: int = 12) -> str:
        """Exact activation patching over all heads on one prompt pair.

        The gold standard, and expensive: re-runs the model once per head. Use
        it to confirm an attribution ranking, not to explore. Score 1.0 means
        patching that head alone fully restores clean behaviour.

        Args:
            pair_index: Which train prompt pair to sweep.
            top_k: How many heads to return.
        """
        pair = ctx.train_pairs[pair_index % len(ctx.train_pairs)]
        r = activation_patching_heads(
            ctx.session, pair.clean, pair.corrupt, pair.correct, pair.wrong
        )
        rows = "\n".join(f"  {row}{col}: {s:+.3f}" for row, col, s in r.top(top_k))
        summary = (
            f"exact head patching (pair {pair_index}), "
            f"clean={r.clean_logit_diff:+.2f} corrupt={r.corrupt_logit_diff:+.2f}:\n{rows}"
        )
        ctx.record("exact_head_patching", {"pair_index": pair_index},
                   f"top {r.top(1)[0][0]}{r.top(1)[0][1]}", COST_EXACT_HEAD_SWEEP)
        return summary

    def ablate(heads: list[list[int]], mode: str = "zero", pair_index: int = 0) -> str:
        """Lesion heads and watch the behaviour change on one prompt.

        Useful for probing self-repair: ablating a name-mover head often does
        less damage than expected because backup heads take over. That
        interaction is exactly why per-head scores do not sum.

        Args:
            heads: Heads to lesion, e.g. [[9, 9], [10, 0]].
            mode: "zero" or "mean".
            pair_index: Which train prompt pair to use.
        """
        parsed = _parse_heads(heads)
        _validate_heads(ctx, parsed)
        pair = ctx.train_pairs[pair_index % len(ctx.train_pairs)]
        r = ablate_heads(
            ctx.session, pair.clean, parsed, mode=mode,
            correct=pair.correct, wrong=pair.wrong,
        )
        summary = (
            f"ablating {len(parsed)} head(s) with mode={mode}: "
            f"logit diff {r.logit_diff_before:+.2f} -> {r.logit_diff_after:+.2f} "
            f"(top token now {r.ablated_top[0][0]!r} p={r.ablated_top[0][1]:.3f})"
        )
        ctx.record("ablate", {"heads": parsed, "mode": mode}, summary, 2)
        return summary

    def score_circuit(
        heads: list[list[int]], metric: str = "logit_diff", ablation: str = "patch"
    ) -> str:
        """MEASURE a circuit's sufficiency and necessity over the prompt distribution.

        This is the tool that turns a claim into a result, and the one your
        final answer is judged on. Sufficiency: does the circuit ALONE
        reproduce the behaviour (everything else ablated)? Necessity: does the
        behaviour COLLAPSE without it? Both are ~[0, 1]; a good circuit scores
        high on both. Reported with 95% bootstrap CIs over prompts.

        The verdict is not a property of the circuit alone — it moves with
        `metric` and `ablation`. A circuit that scores 1.0 under patch and 0.0
        under zero-ablation is a fragile claim. Check at least two settings
        before you commit.

        Args:
            heads: The proposed circuit, e.g. [[9, 9], [9, 6], [10, 0]].
            metric: "logit_diff", "prob_diff", or "kl".
            ablation: "patch", "zero", "mean", or "resample".
        """
        parsed = _parse_heads(heads)
        _validate_heads(ctx, parsed)
        r = batch_circuit_faithfulness(
            ctx.session, ctx.train_pairs, parsed,
            metric=metric, ablation=ablation, include_mlps=ctx.include_mlps,
        )
        s_lo, s_hi = r.sufficiency_ci
        n_lo, n_hi = r.necessity_ci
        scope = "heads+MLPs" if ctx.include_mlps else "heads only"
        summary = (
            f"[{metric}/{ablation}, ablating {scope}] circuit of {len(parsed)} "
            f"components ({' '.join(label(c) for c in parsed)}), n={r.n_pairs}: "
            f"sufficiency={r.sufficiency:.3f} [{s_lo:.2f},{s_hi:.2f}]  "
            f"necessity={r.necessity:.3f} [{n_lo:.2f},{n_hi:.2f}]"
        )
        n_batches = max(1, (len(ctx.train_pairs) + 15) // 16)
        ctx.record("score_circuit", {"heads": parsed, "metric": metric, "ablation": ablation},
                   summary, COST_FAITHFULNESS_PER_BATCH * n_batches)
        return summary

    return [
        StructuredTool.from_function(attribution_ranking),
        StructuredTool.from_function(exact_head_patching),
        StructuredTool.from_function(ablate),
        StructuredTool.from_function(score_circuit),
    ]


# ---------------------------------------------------------------------------
# The terminal tool — how the agent commits to an answer.
# ---------------------------------------------------------------------------


def _make_submit(ctx: ToolContext) -> StructuredTool:
    def submit_circuit(heads: list[list[int]], rationale: str) -> str:
        """Commit your final answer. Call this exactly once, when you are done.

        Your circuit will be scored on a HELD-OUT prompt split you have never
        seen, and compared against the published human-derived circuit. Do not
        pad it: extra heads that do no work cost you necessity. Do not submit
        a circuit you have not measured.

        Args:
            heads: Final circuit as [[layer, head], ...].
            rationale: What each head does and which measurement supports it.
        """
        parsed = _parse_heads(heads)
        _validate_heads(ctx, parsed)
        ctx.submitted_circuit = parsed
        ctx.submitted_rationale = rationale
        ctx.record("submit_circuit", {"heads": parsed}, f"submitted {len(parsed)} heads", 0)
        return f"Recorded final circuit of {len(parsed)} heads. Stop now."

    return StructuredTool.from_function(submit_circuit)


def build_tools(ctx: ToolContext, *, blind: bool = False) -> list[StructuredTool]:
    """Assemble the agent's tool surface.

    Args:
        ctx: Shared run context (budget, evidence log, prompt split).
        blind: If True, withhold every causal/measurement tool. The agent must
            answer from observational evidence and its prior knowledge alone —
            the control condition for the hallucination-rate experiment.
    """
    tools: list[StructuredTool] = _make_observational(ctx)
    if not blind:
        tools += _make_measurement(ctx)
    tools.append(_make_submit(ctx))
    return tools


def make_context(
    session: Session,
    *,
    task: str = "ioi",
    n_train_pairs: int = 16,
    seed: int = 0,
    budget: int = 4000,
    verbose: bool = True,
    include_mlps: bool = True,
    on_evidence: Callable[[Evidence], None] | None = None,
) -> ToolContext:
    """Build a run context with the agent's *train* prompt split.

    The held-out split is deliberately generated elsewhere (``eval.py``) with a
    different seed offset, so it can never leak into the agent's context.

    Raises:
        ValueError: if the model cannot actually perform the task. Screening
            here rather than at scoring time means an agent is never asked to
            explain a behaviour that is not present — which would produce a
            confident circuit for noise.
    """
    get_task(task)  # raises with the list of valid tasks
    pairs = generate_pairs(session, task, n_train_pairs, seed=seed)
    viability = screen_task(session, pairs, task_name=task)
    if not viability.usable:
        raise ValueError(
            f"{session.model_name} cannot perform {task!r} well enough to explain: "
            f"{viability.summary()}"
        )
    return ToolContext(
        session=session,
        train_pairs=pairs,
        task=task,
        include_mlps=include_mlps,
        budget=budget,
        verbose=verbose,
        on_evidence=on_evidence,
    )
