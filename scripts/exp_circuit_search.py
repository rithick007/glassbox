#!/usr/bin/env python3
"""Experiment — faithfulness-guided search vs top-k circuits (Paper 1, Part B).

Hypothesis: circuits picked by thresholding attribution scores (top-k) are
dominated on the faithfulness front by circuits *searched for* faithfulness
directly. Three paths, one plot:

    topk_eap     — top-k components by EAP-IG attribution (the fast standard)
    topk_exact   — top-k components by exact activation patching (the slow one)
    greedy       — our forward selection on measured sufficiency + pruning,
                   seeded from the attribution ranking (the practical recipe)
    greedy_exact — the same search seeded from the exact ranking

The last one is a control, and it exists because the first run without it was
uninterpretable. Greedy lost badly to top-k-exact, but greedy can only select
from its seed ranking's top `pool_size`, and the attribution seed did not
contain the components exact patching ranked first. That leaves two very
different explanations — the search procedure is bad, or the seed is — and no
way to tell them apart. Running the identical search from both seeds separates
them.

Three methodological guards, because this is the part of the paper where it
would be easiest to flatter ourselves:

1. **Held-out scoring.** The search runs on a TRAIN prompt set and every path
   is re-scored on an EVAL set. A greedy search optimising sufficiency would
   otherwise be graded on the metric it just maximised.
2. **A paired significance test.** All paths are scored on the *same* eval
   prompts, so the comparison is paired — and pairing removes the dominant
   between-prompt variance. Reporting "greedy 0.65 vs top-k 0.53" without a
   test is how a difference that is inside the noise gets published. Comparisons
   are Holm-Bonferroni corrected across tasks and baselines.
3. **A level baseline.** Both rankings score heads *and* MLPs. Restricting the
   exact baseline to heads (the obvious implementation, since the standard
   sweep is head-only) would handicap it by vocabulary rather than by ranking
   quality, and on IOI the MLPs carry most of the sufficiency.

Outputs (to runs/circuit_search/):
    search.json — all paths per task, train- and eval-scored, with tests
    search_<model>_<task>.png — sufficiency & necessity vs size + Pareto view

Run it:
    python scripts/exp_circuit_search.py --quick                    # smoke test
    python scripts/exp_circuit_search.py --n-pairs 64 --tasks ioi greater_than acronym
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.components import label  # noqa: E402
from glassbox.analysis.faithfulness import batch_circuit_faithfulness  # noqa: E402
from glassbox.analysis.patching import exact_patching_components  # noqa: E402
from glassbox.analysis.search import (  # noqa: E402
    FaithfulnessEvaluator,
    SearchPoint,
    SearchResult,
    eap_head_ranking,
    greedy_circuit_search,
    topk_path,
)
from glassbox.analysis.stats import holm_bonferroni, paired_bootstrap  # noqa: E402
from glassbox.analysis.determinism import check_gradient_determinism  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS, generate_pairs, screen_task  # noqa: E402


def exact_component_ranking(session: Session, pairs, n_rank_pairs: int = 4,
                            include_mlps: bool = True) -> list:
    """Rank components by mean *exact* patching score — slow, and the gold standard."""
    totals: dict = {}
    used = 0
    for pair in pairs[:n_rank_pairs]:
        scores = exact_patching_components(
            session, pair.clean, pair.corrupt, pair.correct, pair.wrong,
            include_mlps=include_mlps,
        )
        for c, v in scores.items():
            totals[c] = totals.get(c, 0.0) + v
        used += 1
    ranked = sorted(totals.items(), key=lambda kv: kv[1] / max(used, 1), reverse=True)
    return [c for c, _ in ranked]


def rescore(result: SearchResult, evaluator: FaithfulnessEvaluator) -> SearchResult:
    """Re-score a path's circuits on a held-out evaluator (same metric/ablation)."""
    points = [
        SearchPoint(
            size=p.size,
            circuit=p.circuit,
            sufficiency=evaluator.sufficiency(set(p.circuit)),
            necessity=evaluator.necessity(set(p.circuit)),
        )
        for p in result.points
    ]
    return SearchResult(
        method=result.method,
        metric=result.metric,
        ablation=result.ablation,
        n_pairs=evaluator.n_pairs,
        include_mlps=result.include_mlps,
        points=points,
    )


def run_task(session: Session, task_name: str, args) -> dict | None:
    """Search and evaluate one task. Returns None if the task is not viable."""
    print(f"\n{'=' * 70}\n=== {task_name} ===\n{'=' * 70}", flush=True)
    train = generate_pairs(session, task_name, args.n_pairs, seed=0)
    eval_pairs = generate_pairs(session, task_name, args.n_pairs, seed=100)

    viability = screen_task(session, train, task_name=task_name)
    print(viability.summary(), flush=True)
    if not viability.usable:
        print(f"  !! {task_name} not usable on {session.model_name} — skipped", flush=True)
        return None

    scope = "heads_and_mlps" if args.include_mlps else "heads_only"
    print(f"\nRanking components (EAP-IG + exact), scope={scope} ...", flush=True)
    t0 = time.time()
    eap_rank = eap_head_ranking(session, train, include_mlps=args.include_mlps)
    print(f"  EAP-IG  : {time.time() - t0:5.1f}s  top-5 "
          f"{[label(c) for c in eap_rank[:5]]}", flush=True)
    t0 = time.time()
    exact_rank = exact_component_ranking(session, train, include_mlps=args.include_mlps)
    print(f"  exact   : {time.time() - t0:5.1f}s  top-5 "
          f"{[label(c) for c in exact_rank[:5]]}", flush=True)

    kw = dict(metric=args.metric, ablation=args.ablation, max_size=args.max_size,
              include_mlps=args.include_mlps)
    print("\nGreedy faithfulness-guided search (train split) ...", flush=True)
    t0 = time.time()
    greedy = greedy_circuit_search(
        session, train, pool_size=args.pool_size, ranking=eap_rank, **kw
    )
    print(f"  done in {time.time() - t0:.1f}s", flush=True)

    print("\nGreedy again, seeded from the exact ranking (the control) ...", flush=True)
    t0 = time.time()
    greedy_exact = greedy_circuit_search(
        session, train, pool_size=args.pool_size, ranking=exact_rank, **kw
    )
    print(f"  done in {time.time() - t0:.1f}s", flush=True)

    print("\nScoring all paths on the held-out split ...", flush=True)
    evaluator = FaithfulnessEvaluator(
        session, eval_pairs, metric=args.metric, ablation=args.ablation,
        include_mlps=args.include_mlps,
    )

    paths = {
        "greedy": rescore(greedy, evaluator),
        "greedy_exact": rescore(greedy_exact, evaluator),
        "topk_eap": rescore(
            topk_path(session, train, eap_rank, method="topk_eap", **kw), evaluator
        ),
        "topk_exact": rescore(
            topk_path(session, train, exact_rank, method="topk_exact", **kw), evaluator
        ),
    }

    for name, path in paths.items():
        print(f"\n{name} (eval split):", flush=True)
        for p in path.points:
            print(f"  size={p.size:2d}  suff={p.sufficiency:+.3f}  nec={p.necessity:+.3f}  "
                  f"{' '.join(label(c) for c in p.circuit)}", flush=True)

    tests = significance(session, eval_pairs, paths, args)
    return {
        "task": task_name,
        "viability": viability.as_dict(),
        "scope": scope,
        "greedy_train": greedy.as_dict(),
        "greedy_exact_train": greedy_exact.as_dict(),
        "paths_eval": {k: v.as_dict() for k, v in paths.items()},
        "tests": tests,
    }


def significance(session: Session, eval_pairs, paths: dict, args) -> list[dict]:
    """Paired bootstrap: greedy vs each baseline, at matched circuit size.

    Matched size matters. Greedy's best point is often larger than the top-k
    point it beats, and comparing a bigger circuit to a smaller one is not a
    comparison of *methods* — every method improves with more components.
    """
    greedy_points = {p.size: p for p in paths["greedy"].points}
    tests: list[dict] = []
    for baseline in ("topk_eap", "topk_exact", "greedy_exact"):
        for bp in paths[baseline].points:
            gp = greedy_points.get(bp.size)
            if gp is None or gp.circuit == bp.circuit:
                continue  # nothing to compare, or the same set
            a = batch_circuit_faithfulness(
                session, eval_pairs, gp.circuit, metric=args.metric,
                ablation=args.ablation, include_mlps=args.include_mlps,
            ).sufficiency_per_pair
            b = batch_circuit_faithfulness(
                session, eval_pairs, bp.circuit, metric=args.metric,
                ablation=args.ablation, include_mlps=args.include_mlps,
            ).sufficiency_per_pair
            if len(a) != len(b):
                continue  # different prompts survived; not pairable
            r = paired_bootstrap(a, b)
            tests.append({
                "baseline": baseline, "size": bp.size,
                "greedy_sufficiency": gp.sufficiency,
                "baseline_sufficiency": bp.sufficiency,
                "mean_difference": r.mean_difference,
                "ci": list(r.ci), "p_value": r.p_value, "n": r.n,
            })
    return tests


def report_significance(all_tests: list[dict]) -> None:
    """Print the corrected verdicts. This is where Part B stands or falls."""
    if not all_tests:
        print("\nNo paired comparisons were possible.")
        return
    p_values = [t["p_value"] for t in all_tests]
    rejected = holm_bonferroni(p_values)
    wins = sum(1 for t, r in zip(all_tests, rejected) if r and t["mean_difference"] > 0)
    losses = sum(1 for t, r in zip(all_tests, rejected) if r and t["mean_difference"] < 0)

    print(f"\n{'=' * 78}")
    print("PART B VERDICT — greedy vs top-k, paired on held-out prompts, "
          "Holm-Bonferroni corrected")
    print("=" * 78)
    for t, r in zip(all_tests, rejected):
        mark = "SIG" if r else "ns "
        print(f"  [{mark}] {t['task']:14s} {t['baseline']:11s} k={t['size']:<3d} "
              f"greedy={t['greedy_sufficiency']:+.3f} vs {t['baseline_sufficiency']:+.3f}  "
              f"diff={t['mean_difference']:+.3f} "
              f"[{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}] p={t['p_value']:.4f}")
    print("-" * 78)
    print(f"  {wins} significant win(s), {losses} significant loss(es), "
          f"{len(all_tests) - wins - losses} not significant, "
          f"out of {len(all_tests)} comparisons.")
    if wins == 0:
        print("  => The greedy advantage does NOT survive correction on held-out data.")
    print("=" * 78)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], choices=list(TASKS))
    ap.add_argument("--n-pairs", type=int, default=64, help="per split (train and eval)")
    ap.add_argument("--max-size", type=int, default=12)
    ap.add_argument("--pool-size", type=int, default=24)
    ap.add_argument("--metric", default="logit_diff")
    ap.add_argument("--ablation", default="patch")
    ap.add_argument("--heads-only", dest="include_mlps", action="store_false",
                    help="restrict search and ablation to attention heads "
                         "(reproduces prior work's convention; inflates sufficiency)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu",
                    help="torch device (gradient-based; CPU is the default because MPS backward passes are not reproducible across processes)")
    ap.add_argument("--out", default="runs/circuit_search")
    ap.set_defaults(include_mlps=True)
    args = ap.parse_args()
    if args.quick:
        args.n_pairs, args.max_size, args.pool_size = 8, 5, 10

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...", flush=True)
    session = Session.load(args.model, device=args.device)
    check_gradient_determinism(session, strict=True)

    results, all_tests = [], []
    for task_name in args.tasks:
        block = run_task(session, task_name, args)
        if block is None:
            continue
        results.append(block)
        for t in block["tests"]:
            all_tests.append({**t, "task": task_name})
        make_figure(block, args.model, out_dir)
        # Checkpoint per task — this run is long enough to be worth protecting.
        (out_dir / "search.json").write_text(json.dumps({
            "model": args.model, "metric": args.metric, "ablation": args.ablation,
            "n_pairs": args.n_pairs, "tasks": results,
        }, indent=2))

    report_significance(all_tests)
    (out_dir / "search.json").write_text(json.dumps({
        "model": args.model, "metric": args.metric, "ablation": args.ablation,
        "n_pairs": args.n_pairs, "tasks": results, "all_tests": all_tests,
    }, indent=2))
    print(f"\nWrote {out_dir / 'search.json'}")


def make_figure(block: dict, model_name: str, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"greedy": "o-", "greedy_exact": "D-",
              "topk_eap": "s--", "topk_exact": "^--"}
    paths = block["paths_eval"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, path in paths.items():
        pts = path["points"]
        sizes = [p["size"] for p in pts]
        suff = [p["sufficiency"] for p in pts]
        nec = [p["necessity"] for p in pts]
        axes[0].plot(sizes, suff, styles.get(name, "o-"), label=name)
        axes[1].plot(sizes, nec, styles.get(name, "o-"), label=name)
        axes[2].plot(suff, nec, styles.get(name, "o-"), label=name, alpha=0.8)
    axes[0].set_xlabel("circuit size (components)"); axes[0].set_ylabel("sufficiency (held-out)")
    axes[1].set_xlabel("circuit size (components)"); axes[1].set_ylabel("necessity (held-out)")
    axes[2].set_xlabel("sufficiency"); axes[2].set_ylabel("necessity")
    axes[2].set_title("the faithfulness Pareto view")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(
        f"{model_name} · {block['task']} · scope={block['scope']}: "
        "searched-for-faithfulness vs top-k"
    )
    fig.tight_layout()
    out = out_dir / f"search_{model_name}_{block['task']}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"figure -> {out}", flush=True)


if __name__ == "__main__":
    main()
