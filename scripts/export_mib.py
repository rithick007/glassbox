#!/usr/bin/env python3
"""Export this project's circuits as MIB submission files.

MIB (Mueller et al. 2025) is the benchmark that would make these circuits
comparable to other systems. Its circuit-localization track takes a JSON graph
of node/edge membership, optionally with importance scores.

This turns "no external number is reported" from a gap into one command. What
it does *not* do is run MIB's evaluation, which needs their datasets and their
`eap` package; that step is stated plainly rather than implied.

    python scripts/export_mib.py
    # -> runs/mib_submission/ioi.json, greater_than.json, acronym.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.components import parse_components  # noqa: E402
from glassbox.analysis.mib import (  # noqa: E402
    edge_scores_from_glassbox,
    to_mib_graph,
    write_mib_circuit,
)
from glassbox.session import Session  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--edges", default="outputs/edge_circuits/edges.json")
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/mib_submission")
    args = ap.parse_args()

    edges_path = REPO_ROOT / args.edges
    if not edges_path.exists():
        raise SystemExit(
            f"Edges file not found at {edges_path}. To export a new run, pass "
            "--edges runs/edge_circuits/edges.json."
        )
    data = json.loads(edges_path.read_text())

    print(f"Loading {args.model} on {args.device} ...")
    session = Session.load(args.model, device=args.device)
    cfg = session.model.cfg
    out_dir = REPO_ROOT / args.out

    for task in data.get("tasks", []):
        name = task["task"]
        # The nodes an edge-level circuit induces: exactly what edges.py
        # already computes, so the submission and the paper's Table VII
        # describe the same object.
        circuit = parse_components(task["edge_nodes"])
        scores = edge_scores_from_glassbox(
            (e["edge"], e["score"]) for e in task["top_edges"]
        )
        graph = to_mib_graph(cfg, circuit, edge_scores=scores)
        path = write_mib_circuit(out_dir / f"{name}.json", graph)

        n_in = sum(1 for v in graph["nodes"].values() if v["in_graph"])
        n_mlp = sum(
            1 for k, v in graph["nodes"].items()
            if v["in_graph"] and k.startswith("m")
        )
        print(f"  {name:<14} {n_in:>3} nodes in graph ({n_mlp} MLPs), "
              f"{len(graph['edges'])} scored edges -> {path.name}")

    print(f"\nWrote {args.out}/")
    print(
        "Note: this is the submission *format*, not a score. Running MIB's\n"
        "evaluation additionally needs their datasets and the `eap` package:\n"
        "    https://github.com/hannamw/MIB-circuit-track"
    )


if __name__ == "__main__":
    main()
