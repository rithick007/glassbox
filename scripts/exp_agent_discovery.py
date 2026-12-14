#!/usr/bin/env python3
"""Experiment — the experimenter as a variable (Paper 1, Part C).

Parts A and B establish that a faithfulness verdict depends on the
experimenter's choices. This runner asks what happens when the experimenter is
an LLM agent choosing those degrees of freedom itself. It runs the LangGraph
interpretability agent on each task, then scores what the agent submitted on a
held-out prompt split it never saw, against top-k EAP-IG, faithfulness-guided
greedy search, the published circuit where one exists, and a random baseline.

`--blind-control` is what carries the argument. It runs the *same* agent with
every causal tool removed, so it must answer from observation plus its prior
knowledge of the model. The gap in measured held-out faithfulness between the
two conditions quantifies something the field asserts but does not measure:
how much of an LLM's mechanistic explanation survives being forced to test it.
The grounding rate — the fraction of submitted components the agent actually
measured — is the same question asked per component.

Outputs (to runs/agent_discovery/):
    runs.json                    — every run: circuit, rationale, evidence log, scores
    agent_vs_baselines_<task>.png — sufficiency x necessity, agent vs baselines
    grounded_vs_blind.png        — the control comparison

Needs one LLM API key. The provider is whichever key is set — Anthropic,
Google AI Studio, Groq or OpenRouter, the last three of which have free tiers
that can run this. See glassbox/agent/llm.py. Nothing else in the project
needs a key.

    export GOOGLE_API_KEY=...          # free: https://aistudio.google.com/apikey
    python scripts/exp_agent_discovery.py --quick
    python scripts/exp_agent_discovery.py --seeds 5 --blind-control \
        --tasks ioi greater_than acronym

The agent model is recorded in runs.json and must be named wherever the
numbers are reported: a free-tier model and a frontier model are not
interchangeable evidence about what an LLM agent can discover.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.agent.eval import evaluate_run  # noqa: E402
from glassbox.analysis.components import label  # noqa: E402
from glassbox.agent.graph import run_discovery  # noqa: E402
from glassbox.agent.state import AgentConfig  # noqa: E402
from glassbox.analysis.determinism import check_gradient_determinism  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS  # noqa: E402



def _write(out_path, latest_path, agent_desc: str, model: str, records: list) -> None:
    """Write this sweep, and point runs.json at it.

    Two files rather than one: the timestamped file is the durable record, and
    runs.json is a convenience copy so downstream tooling has a stable path.
    Writing both keeps the "latest" convention without making a rerun
    destructive.
    """
    payload = json.dumps(
        {"agent": agent_desc, "model_under_study": model, "records": records},
        indent=2,
    )
    out_path.write_text(payload)
    latest_path.write_text(payload)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2-small", help="model under study")
    # cpu, not mps: the agent calls attribution_ranking, which is gradient-based
    # and not reproducible across processes on MPS (see analysis/determinism.py).
    # An agent seeded by a ranking that changes between runs is not a benchmark.
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"],
                    help="device for the model under study; keep cpu for gradient work")
    ap.add_argument("--provider", default="auto",
                    help="LLM provider driving the agent: auto|anthropic|google|groq|openrouter. "
                         "auto picks whichever API key is set.")
    ap.add_argument("--agent-model", default=None,
                    help="model driving the agent; defaults to the provider's own default")
    ap.add_argument("--seeds", type=int, default=3, help="independent runs (different prompt seeds)")
    ap.add_argument("--budget", type=int, default=4000, help="forward-pass budget per run")
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--n-train", type=int, default=16, help="prompt pairs the agent may use")
    ap.add_argument("--n-heldout", type=int, default=32, help="prompt pairs for scoring")
    ap.add_argument("--blind-control", action="store_true",
                    help="also run the no-measurement-tools control condition")
    ap.add_argument("--quick", action="store_true", help="1 seed, small splits — smoke run")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], choices=list(TASKS),
                    help="behaviours to discover circuits for; the paper runs all three")
    ap.add_argument("--heads-only", dest="include_mlps", action="store_false",
                    help="hide MLPs from the agent (reproduces prior work's convention)")
    ap.add_argument("--out", default="runs/agent_discovery")
    ap.set_defaults(include_mlps=True)
    args = ap.parse_args()

    if args.quick:
        args.seeds, args.n_train, args.n_heldout, args.budget = 1, 8, 16, 1500

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve the LLM before loading GPT-2. A missing API key is the most
    # likely way this script fails, and discovering that after a 30-second
    # model load — or worse, three tasks into a multi-hour sweep — wastes the
    # run for a reason that was knowable at second zero.
    from glassbox.agent.llm import describe, resolve_provider

    try:
        provider = resolve_provider(args.provider)
    except RuntimeError as e:
        # The message already says everything needed; a traceback on top of it
        # only buries the three lines someone has to act on.
        raise SystemExit(f"\n{e}\n") from None
    agent_desc = describe(provider, args.agent_model)
    print(f"Agent driven by {agent_desc}")

    print(f"Loading {args.model} on {args.device} ...")
    session = Session.load(args.model, device=args.device)
    check_gradient_determinism(session, strict=True)

    conditions = [False] + ([True] if args.blind_control else [])
    records: list[dict] = []
    # Never clobber a previous sweep. Agent episodes cost API calls against a
    # daily quota, so a completed run is expensive and irreplaceable — a rerun
    # that fails on request one must not destroy the results of the run before
    # it. (This is not hypothetical: it happened, and a successful blind-
    # condition episode was lost to a quota error in the very next attempt.)
    # runs.json stays the pointer to the newest sweep; every sweep also keeps
    # its own timestamped file.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"runs-{stamp}.json"
    latest_path = out_dir / "runs.json"
    existing = sorted(out_dir.glob("runs-*.json"))
    if existing:
        print(f"({len(existing)} previous sweep(s) preserved in {out_dir.name}/)",
              flush=True)

    for task_name in args.tasks:
        print(f"\n{'#' * 70}\n### task: {task_name}\n{'#' * 70}", flush=True)
        for blind in conditions:
            condition = "blind" if blind else "grounded"
            for seed in range(args.seeds):
                print(f"\n=== {task_name} · {condition} · seed {seed} ===", flush=True)
                cfg = AgentConfig(
                    provider=args.provider,
                    model=args.agent_model,
                    task=task_name,
                    max_steps=args.max_steps,
                    max_forward_passes=args.budget,
                    n_train_pairs=args.n_train,
                    n_heldout_pairs=args.n_heldout,
                    blind=blind,
                    include_mlps=args.include_mlps,
                    seed=seed,
                )
                t0 = time.time()
                try:
                    result = run_discovery(session, cfg)
                except Exception as e:  # a failed episode is data, not a crash
                    # Keep the traceback. A one-line error message is enough to
                    # notice a failure and not enough to fix it, and these
                    # episodes cost API calls to reproduce.
                    tb = traceback.format_exc()
                    print(f"  run failed: {type(e).__name__}: {e}", flush=True)
                    print(textwrap.indent(tb, "    "), flush=True)
                    records.append({"task": task_name, "condition": condition,
                                    "seed": seed, "error": f"{type(e).__name__}: {e}",
                                    "traceback": tb})
                    continue
                elapsed = time.time() - t0

                labels = " ".join(label(c) for c in result.circuit) or "(nothing submitted)"
                print(f"  -> {result.stop_reason}: {labels} "
                      f"({result.steps} steps, {result.forward_passes} passes, "
                      f"{elapsed:.0f}s)", flush=True)

                comparison = evaluate_run(
                    session, result, n_heldout=args.n_heldout,
                    # Baselines depend only on the task, not the condition, so
                    # computing them once per task is enough — and they are the
                    # expensive part of scoring.
                    with_baselines=not blind,
                )
                print(comparison.table(), flush=True)

                records.append({
                    "task": task_name,
                    "condition": condition,
                    "seed": seed,
                    "wall_seconds": elapsed,
                    "run": result.as_dict(),
                    "comparison": comparison.as_dict(),
                })
                # Checkpoint every run: agent episodes cost API calls, and
                # losing a completed one to a later crash means paying twice.
                _write(out_path, latest_path, agent_desc, args.model, records)

    _write(out_path, latest_path, agent_desc, args.model, records)
    print(f"\nWrote {out_path}")

    ok = [r for r in records if "comparison" in r]
    if ok:
        make_figures(ok, out_dir)
        report(ok)


def report(records: list[dict]) -> None:
    """Print the two headline numbers."""
    def mean(xs):
        xs = [x for x in xs if x == x]  # drop NaN
        return sum(xs) / len(xs) if xs else float("nan")

    print("\n" + "=" * 78)
    print("PART C — does forcing the agent to measure change what it claims?")
    print("=" * 78)
    for task_name in sorted({r["task"] for r in records}):
        print(f"\n{task_name}:")
        for cond in ("grounded", "blind"):
            rows = [r for r in records
                    if r["condition"] == cond and r["task"] == task_name]
            if not rows:
                continue
            agents = [r["comparison"]["agent"] for r in rows]
            has_ref = rows[0]["comparison"].get("has_reference", True)
            agreement = (
                f"F1={mean(a['f1'] for a in agents):.2f}  " if has_ref
                else "F1=n/a   "
            )
            print(
                f"  {cond:<9} n={len(rows)}  "
                f"suff={mean(a['sufficiency'] for a in agents):+.3f}  "
                f"nec={mean(a['necessity'] for a in agents):+.3f}  "
                f"{agreement}"
                f"grounding={mean(a['grounding_rate'] for a in agents):.2f}  "
                f"passes={mean(a['forward_passes'] for a in agents):.0f}"
            )
        # A run that never submitted has sufficiency nan, and averaging it in
        # produces "measurement is worth +nan sufficiency" -- a line that reads
        # like a result and is not one. Drop non-submitting runs from the gap,
        # and say how many were dropped, because a gap computed over one arm of
        # a two-arm comparison is not a gap.
        def _scored(condition: str) -> list[float]:
            return [s for r in records
                    if r["condition"] == condition and r["task"] == task_name
                    for s in [r["comparison"]["agent"]["sufficiency"]]
                    if s == s]

        g, b = _scored("grounded"), _scored("blind")
        n_g = sum(1 for r in records
                  if r["condition"] == "grounded" and r["task"] == task_name)
        n_b = sum(1 for r in records
                  if r["condition"] == "blind" and r["task"] == task_name)
        if g and b:
            gap = mean(g) - mean(b)
            note = ""
            if len(g) < n_g or len(b) < n_b:
                note = (f"  (over {len(g)}/{n_g} grounded, {len(b)}/{n_b} blind"
                        f" — the rest never submitted)")
            print(f"  -> measurement is worth {gap:+.3f} sufficiency"
                  f" on this task{note}")
        elif n_g or n_b:
            print(f"  -> no gap reportable: {len(g)}/{n_g} grounded and "
                  f"{len(b)}/{n_b} blind runs submitted a circuit")
    failures = [r for r in records if "error" in r]
    if failures:
        print(f"\n  ({len(failures)} run(s) failed — see runs.json)")
    print("=" * 78)


def make_figures(records: list[dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for task_name in sorted({r["task"] for r in records}):
        grounded = [r for r in records
                    if r["condition"] == "grounded" and r["task"] == task_name]
        if not grounded:
            continue
        fig, ax = plt.subplots(figsize=(7, 6))
        comp = grounded[0]["comparison"]
        for i, r in enumerate(grounded):
            a = r["comparison"]["agent"]
            ax.scatter(a["sufficiency"], a["necessity"], s=140, marker="*",
                       color="crimson", zorder=3, label="agent" if i == 0 else None)
        for b in comp["baselines"]:
            ax.scatter(b["sufficiency"], b["necessity"], s=60, zorder=2, label=b["name"])
        ax.set_xlabel("sufficiency (held-out)")
        ax.set_ylabel("necessity (held-out)")
        ax.set_title(f"{task_name}: agent-discovered circuit vs baselines\n"
                     "(scored on prompts the agent never saw)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        p = out_dir / f"agent_vs_baselines_{task_name}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f"  figure -> {p}")

    conds = sorted({r["condition"] for r in records})
    if len(conds) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, key, title in zip(
            axes, ("sufficiency", "grounding_rate"),
            ("held-out sufficiency", "grounding rate"),
        ):
            for i, cond in enumerate(conds):
                vals = [
                    r["comparison"]["agent"][key]
                    for r in records if r["condition"] == cond
                ]
                vals = [v for v in vals if v == v]
                ax.bar(i, sum(vals) / len(vals) if vals else 0, width=0.5)
                ax.scatter([i] * len(vals), vals, color="k", zorder=3, s=18)
            ax.set_xticks(range(len(conds)), conds)
            ax.set_title(title)
            ax.grid(alpha=0.3, axis="y")
        fig.suptitle("Does forcing the agent to measure change what it claims?")
        fig.tight_layout()
        p = out_dir / "grounded_vs_blind.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f"  figure -> {p}")


if __name__ == "__main__":
    main()
