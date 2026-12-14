#!/usr/bin/env python3
"""Experiment — does attribution patching systematically under-rank MLPs?

Where this question came from
-----------------------------
It was not planned. The Part B search run printed both rankings side by side
and they disagreed in a specific, repeated way:

    IOI           EAP-IG top-5:  L9MLP  L8H10  L11H10  L9H9   L9H7
                  exact  top-5:  L0MLP  L9H9   L4H11   L8H10  L7H9

    greater-than  EAP-IG top-5:  L4H8   L9H5   L0H5    L1MLP  L10H0
                  exact  top-5:  L0MLP  L9MLP  L10MLP  L9H1   L8MLP

Exact patching puts MLPs at the top; attribution patching mostly does not. That
matters far beyond a ranking quibble, because of how the three findings compose:

  1. MLPs carry most of the measured sufficiency (Part A's scope result).
  2. Attribution under-ranks MLPs relative to exact patching (this experiment).
  3. Therefore attribution-seeded discovery systematically misses the
     components that carry the behaviour — which is exactly what Part B
     observed, where greedy seeded from an attribution pool never considered
     L0MLP and topped out at 0.01 sufficiency while top-k-exact reached 0.74.

The head-only convention hid this: a pipeline that never ranks MLPs cannot
notice that its ranking of them is wrong.

What is measured
----------------
Attribution (plain and IG) against exact patching, as a ranking-agreement
problem, reported *separately for heads and MLPs*. An aggregate correlation is
the wrong summary here — it is dominated by the 144 heads and can look healthy
while the 12 MLPs, which are the consequential ones, are ranked at chance.

Outputs (to runs/attribution_quality/):
    quality.json — per task: correlations, top-k recall, MLP share of the top-k

Run it:
    python scripts/exp_attribution_quality.py --tasks ioi greater_than acronym
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.components import label  # noqa: E402
from glassbox.analysis.eap import attribution_patching_components  # noqa: E402
from glassbox.analysis.patching import exact_patching_components  # noqa: E402
from glassbox.analysis.determinism import check_gradient_determinism  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS, generate_pairs, screen_task  # noqa: E402


def spearman(a: list[float], b: list[float]) -> float:
    """Rank correlation without a scipy dependency."""
    n = len(a)
    if n < 2:
        return float("nan")

    def ranks(xs: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: xs[i])
        r = [0.0] * n
        i = 0
        while i < n:  # average ranks within ties
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else float("nan")


def topk_recall(approx: dict, exact: dict, k: int, kind: str | None = None) -> float:
    """Fraction of exact patching's top-k that the approximation also ranks top-k."""
    def top(d: dict) -> list:
        items = [(c, v) for c, v in d.items() if kind is None or c[0] == kind]
        return [c for c, _ in sorted(items, key=lambda kv: -kv[1])[:k]]

    ref = set(top(exact))
    return len(ref & set(top(approx))) / len(ref) if ref else float("nan")


def run_task(session: Session, task_name: str, args) -> dict | None:
    print(f"\n{'=' * 80}\n=== {task_name} ===\n{'=' * 80}", flush=True)
    pairs = generate_pairs(session, task_name, args.n_pairs, seed=0)
    v = screen_task(session, pairs, task_name=task_name)
    print(v.summary(), flush=True)
    if not v.usable:
        return None

    print(f"\nAveraging rankings over {args.n_attr_pairs} pairs "
          "(exact is ~1 forward pass per component) ...", flush=True)
    totals: dict[str, dict] = {"eap": {}, "eap_ig": {}, "exact": {}}
    for pair in pairs[: args.n_attr_pairs]:
        runs = {
            "eap": attribution_patching_components(
                session, pair.clean, pair.corrupt, pair.correct, pair.wrong,
                integrated=False),
            "eap_ig": attribution_patching_components(
                session, pair.clean, pair.corrupt, pair.correct, pair.wrong,
                integrated=True),
            "exact": exact_patching_components(
                session, pair.clean, pair.corrupt, pair.correct, pair.wrong),
        }
        for name, scores in runs.items():
            for c, s in scores.items():
                totals[name][c] = totals[name].get(c, 0.0) + s
    for name in totals:
        totals[name] = {c: s / args.n_attr_pairs for c, s in totals[name].items()}

    exact = totals["exact"]
    keys = sorted(exact)
    block: dict = {"task": task_name, "methods": {}}

    print(f"\n{'method':<10}{'r (all)':>10}{'r (heads)':>12}{'r (MLPs)':>11}"
          f"{'top10 recall':>15}{'MLP recall':>13}")
    print("-" * 80)
    for name in ("eap", "eap_ig"):
        approx = totals[name]
        a_all = [approx[c] for c in keys]
        e_all = [exact[c] for c in keys]
        heads = [c for c in keys if c[0] == "head"]
        mlps = [c for c in keys if c[0] == "mlp"]
        stats = {
            "r_all": spearman(a_all, e_all),
            "r_heads": spearman([approx[c] for c in heads], [exact[c] for c in heads]),
            "r_mlps": spearman([approx[c] for c in mlps], [exact[c] for c in mlps]),
            "top10_recall": topk_recall(approx, exact, 10),
            "mlp_top5_recall": topk_recall(approx, exact, 5, kind="mlp"),
        }
        block["methods"][name] = stats
        print(f"{name:<10}{stats['r_all']:>10.3f}{stats['r_heads']:>12.3f}"
              f"{stats['r_mlps']:>11.3f}{stats['top10_recall']:>15.0%}"
              f"{stats['mlp_top5_recall']:>13.0%}")

    # How much of the top-10 is MLPs, by each method? If exact says "mostly
    # MLPs" and attribution says "mostly heads", that is the failure in one line.
    print()
    for name in ("exact", "eap_ig", "eap"):
        top10 = sorted(totals[name].items(), key=lambda kv: -kv[1])[:10]
        n_mlp = sum(1 for c, _ in top10 if c[0] == "mlp")
        block.setdefault("top10", {})[name] = [label(c) for c, _ in top10]
        block.setdefault("mlp_share_top10", {})[name] = n_mlp / 10
        print(f"  {name:<8} top-10 is {n_mlp}/10 MLPs: "
              f"{' '.join(label(c) for c, _ in top10)}", flush=True)
    return block


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], choices=list(TASKS))
    ap.add_argument("--n-pairs", type=int, default=32)
    ap.add_argument("--n-attr-pairs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu",
                    help="torch device (gradient-based; CPU is the default because MPS backward passes are not reproducible across processes)")
    ap.add_argument("--out", default="runs/attribution_quality")
    args = ap.parse_args()
    if args.quick:
        args.n_pairs, args.n_attr_pairs = 8, 2

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.model} ...", flush=True)
    session = Session.load(args.model, device=args.device)
    check_gradient_determinism(session, strict=True)

    results = []
    for task_name in args.tasks:
        block = run_task(session, task_name, args)
        if block:
            results.append(block)
            (out_dir / "quality.json").write_text(
                json.dumps({"model": args.model, "tasks": results}, indent=2))

    if results:
        print(f"\n{'=' * 80}\nSUMMARY — rank agreement with exact patching\n{'=' * 80}")
        print(f"{'task':<16}{'method':<10}{'heads':>10}{'MLPs':>10}"
              f"{'MLP share of top-10 (exact / approx)':>40}")
        print("-" * 80)
        for r in results:
            for name, s in r["methods"].items():
                print(f"{r['task']:<16}{name:<10}{s['r_heads']:>10.3f}{s['r_mlps']:>10.3f}"
                      f"{r['mlp_share_top10']['exact']:>27.0%}"
                      f" / {r['mlp_share_top10'][name]:.0%}")
        print("=" * 80)
        print(f"Wrote {out_dir / 'quality.json'}")


if __name__ == "__main__":
    main()
