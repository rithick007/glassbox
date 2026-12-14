#!/usr/bin/env python3
"""Experiment — does the scope finding survive at edge level? (Paper 1, Part A)

The node-level result is that a circuit's measured sufficiency depends on
whether MLPs are ablatable. It is tempting to assert that this "applies a
fortiori to edges" and move on. This runner tests it instead, because the
assertion could easily be false: edge-level discovery might simply route around
the MLPs, finding head-to-head paths that carry the behaviour on their own — in
which case head-only *edge* circuits would be defensible where head-only node
circuits are not.

Three questions, in order of what a reviewer will ask:

1. **Does edge-level discovery find the same components as node-level?** If the
   node set collapsed from the top-k edges matches the top-k nodes, edges are a
   finer description of the same answer. If it differs, the node-level
   literature has been describing the wrong set.
2. **Do MLPs appear in the top edges at all?** If the highest-scoring edges are
   head-to-head, the head-only convention has a defence at edge level.
3. **Does the scope effect persist?** Score the edge-derived node set under both
   ablation scopes, exactly as the node-level grid does, and compare the swing
   to the node-level circuits from that grid.

Outputs (to runs/edge_circuits/):
    edges.json  — top edges per task, node overlap, and the scope comparison

Run it:
    python scripts/exp_edge_circuits.py --quick
    python scripts/exp_edge_circuits.py --tasks ioi greater_than acronym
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
from glassbox.analysis.edges import edge_attribution, edges_to_nodes, top_edges  # noqa: E402
from glassbox.analysis.faithfulness import batch_circuit_faithfulness  # noqa: E402
from glassbox.analysis.search import eap_head_ranking  # noqa: E402
from glassbox.analysis.determinism import check_gradient_determinism  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS, generate_pairs, screen_task  # noqa: E402


def jaccard(a: list, b: list) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


def run_task(session: Session, task_name: str, args) -> dict | None:
    print(f"\n{'=' * 78}\n=== {task_name} ===\n{'=' * 78}", flush=True)
    pairs = generate_pairs(session, task_name, args.n_pairs, seed=0)
    viability = screen_task(session, pairs, task_name=task_name)
    print(viability.summary(), flush=True)
    if not viability.usable:
        print(f"  !! not usable — skipped", flush=True)
        return None

    # Edge attribution is per-prompt; average over a handful, as with nodes.
    print(f"\nEdge attribution over {args.n_attr_pairs} pairs "
          f"(slots={','.join(args.slots)}) ...", flush=True)
    t0 = time.time()
    totals: dict = {}
    for pair in pairs[: args.n_attr_pairs]:
        scores = edge_attribution(
            session, pair.clean, pair.corrupt, pair.correct, pair.wrong,
            integrated=True, slots=tuple(args.slots),
        )
        for e, v in scores.items():
            totals[e] = totals.get(e, 0.0) + v
    totals = {e: v / args.n_attr_pairs for e, v in totals.items()}
    print(f"  {len(totals)} edges scored in {time.time() - t0:.1f}s", flush=True)

    top = top_edges(totals, k=args.top_edges)
    print(f"\nTop {args.top_edges} edges:")
    for es in top:
        print(f"  {es.name:<28} {es.score:+.4f}", flush=True)

    # Q2: do MLPs appear among the top edges?
    mlp_incident = sum(
        1 for es in top if es.edge[0][0] == "mlp" or es.edge[1][0] == "mlp"
    )
    print(f"\n  MLP-incident edges in the top {args.top_edges}: "
          f"{mlp_incident} ({mlp_incident / len(top):.0%})", flush=True)

    # Q1: does the edge-derived node set match node-level discovery?
    edge_nodes = edges_to_nodes(totals, k=args.top_edges)
    node_rank = eap_head_ranking(session, pairs, include_mlps=True)
    node_top = node_rank[: len(edge_nodes)]
    overlap = jaccard(edge_nodes, node_top)
    print(f"\n  edge-derived nodes ({len(edge_nodes)}): "
          f"{' '.join(label(c) for c in edge_nodes)}")
    print(f"  node-level top-{len(edge_nodes)}     : "
          f"{' '.join(label(c) for c in node_top)}")
    print(f"  Jaccard overlap: {overlap:.2f}", flush=True)

    # Q3: does the scope effect persist for the edge-derived circuit?
    scope: dict[str, float] = {}
    for name, include_mlps in (("heads_only", False), ("heads_and_mlps", True)):
        r = batch_circuit_faithfulness(
            session, pairs, edge_nodes, metric="logit_diff",
            ablation="patch", include_mlps=include_mlps,
        )
        scope[name] = r.sufficiency
        print(f"  sufficiency ({name:<14}) = {r.sufficiency:+.3f}", flush=True)
    swing = abs(scope["heads_only"] - scope["heads_and_mlps"])
    print(f"  => scope swing for the edge-derived circuit: {swing:.3f}", flush=True)

    return {
        "task": task_name,
        "n_edges_scored": len(totals),
        "top_edges": [{"edge": es.name, "score": es.score} for es in top],
        "mlp_incident_fraction": mlp_incident / len(top) if top else 0.0,
        "edge_nodes": [list(c) for c in edge_nodes],
        "node_level_top": [list(c) for c in node_top],
        "jaccard_overlap": overlap,
        "scope": scope,
        "scope_swing": swing,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], choices=list(TASKS))
    ap.add_argument("--n-pairs", type=int, default=32, help="pairs for faithfulness scoring")
    ap.add_argument("--n-attr-pairs", type=int, default=4,
                    help="pairs averaged for edge attribution (this is the expensive part)")
    ap.add_argument("--top-edges", type=int, default=25)
    ap.add_argument("--slots", nargs="+", default=["v", "mlp"],
                    choices=["q", "k", "v", "mlp"],
                    help="which input paths to score; v+mlp is the standard cheap subset")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu",
                    help="torch device (gradient-based; CPU is the default because MPS backward passes are not reproducible across processes)")
    ap.add_argument("--out", default="runs/edge_circuits")
    args = ap.parse_args()
    if args.quick:
        args.n_pairs, args.n_attr_pairs, args.top_edges = 8, 2, 12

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
            (out_dir / "edges.json").write_text(json.dumps(
                {"model": args.model, "slots": args.slots, "tasks": results}, indent=2
            ))

    if results:
        print(f"\n{'=' * 78}\nEDGE-LEVEL SUMMARY\n{'=' * 78}")
        print(f"{'task':<16}{'MLP-incident':>14}{'node overlap':>14}"
              f"{'scope swing':>14}")
        print("-" * 78)
        for r in results:
            print(f"{r['task']:<16}{r['mlp_incident_fraction']:>13.0%}"
                  f"{r['jaccard_overlap']:>14.2f}{r['scope_swing']:>14.3f}")
        print("=" * 78)
        print(f"Wrote {out_dir / 'edges.json'}")


if __name__ == "__main__":
    main()
