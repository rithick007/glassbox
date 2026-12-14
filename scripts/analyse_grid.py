#!/usr/bin/env python3
"""Analyse the stress-test grid — the claims, stated the way they survive scrutiny.

Why this is a separate script from the runner
---------------------------------------------
The runner prints a marginal mean per factor, and a marginal mean is the wrong
summary here. Sufficiency on IOI is around +1.07 under the ``swap`` corruption
and around -1.30 under ``abc``; their mean is ~0.03, which reads as "the
circuit does nothing" when the truth is "it does opposite things under two
defensible corruptions". Averaging across a sign flip destroys the finding and
would have had us report a null.

So this script reports:

1. **The scope effect per prompt set**, never averaged across sets whose signs
   disagree, with the standard protocol (corrupt-patching, logit difference)
   called out as the headline.
2. **Replication across tasks** — the same effect on a different mechanism is
   what makes it a claim about methodology rather than about IOI.
3. **Out-of-range diagnostics.** Sufficiency is normalised to sit in roughly
   [0, 1]; values outside that mean the circuit-only run beat the intact model
   or fell below the all-ablated reference, which invalidates the reading of
   the number as "fraction of behaviour explained". How often that happens is
   itself a result about the metric.

Run it after the grid:
    python scripts/exp_faithfulness_grid.py --n-pairs 64
    python scripts/analyse_grid.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.stats import variance_decomposition  # noqa: E402

STANDARD = {"metric": "logit_diff", "ablation": "patch"}
FACTORS = ["scope", "metric", "ablation", "template_set", "corruption", "circuit",
           "task", "model"]


def ok(v) -> bool:
    return v is not None and v == v


def scope_effect(cells: list[dict]) -> None:
    """The headline, per prompt set. Never averaged across a sign flip."""
    std = [c for c in cells
           if all(c.get(k) == v for k, v in STANDARD.items()) and ok(c.get("sufficiency"))]
    print("\n" + "=" * 86)
    print("SCOPE EFFECT — standard protocol (corrupt-patching, logit difference)")
    print("=" * 86)
    print(f"{'task':<14}{'circuit':<15}{'prompts':<16}"
          f"{'heads only':>12}{'heads+MLPs':>12}{'swing':>10}")
    print("-" * 86)
    swings: list[float] = []
    for task in sorted({c["task"] for c in std}):
        for circuit in sorted({c["circuit"] for c in std if c["task"] == task}):
            for tset in sorted({c["template_set"] for c in std}):
                for corr in sorted({c["corruption"] for c in std if c["task"] == task}):
                    sel = [c for c in std if c["task"] == task and c["circuit"] == circuit
                           and c["template_set"] == tset and c["corruption"] == corr]
                    ho = [c["sufficiency"] for c in sel if c["scope"] == "heads_only"]
                    hm = [c["sufficiency"] for c in sel if c["scope"] == "heads_and_mlps"]
                    if not (ho and hm):
                        continue
                    swing = abs(ho[0] - hm[0])
                    swings.append(swing)
                    print(f"{task:<14}{circuit:<15}{tset[:4] + '/' + corr:<16}"
                          f"{ho[0]:>12.3f}{hm[0]:>12.3f}{swing:>10.3f}")
    if swings:
        print("-" * 86)
        print(f"  {len(swings)} comparisons · median swing {statistics.median(swings):.3f} "
              f"· min {min(swings):.3f} · max {max(swings):.3f}")
    print("=" * 86)


def replication(cells: list[dict]) -> None:
    """Does the effect hold on a different mechanism, or is it about IOI?"""
    std = [c for c in cells
           if all(c.get(k) == v for k, v in STANDARD.items()) and ok(c.get("sufficiency"))]
    print("\nREPLICATION ACROSS TASKS (literature/discovered circuits, standard protocol)")
    print("-" * 86)
    for task in sorted({c["task"] for c in std}):
        sel = [c for c in std if c["task"] == task]
        pairs = []
        for circuit in sorted({c["circuit"] for c in sel}):
            for tset in sorted({c["template_set"] for c in sel}):
                for corr in sorted({c["corruption"] for c in sel}):
                    g = [c for c in sel if c["circuit"] == circuit
                         and c["template_set"] == tset and c["corruption"] == corr]
                    ho = [c["sufficiency"] for c in g if c["scope"] == "heads_only"]
                    hm = [c["sufficiency"] for c in g if c["scope"] == "heads_and_mlps"]
                    if ho and hm:
                        pairs.append(abs(ho[0] - hm[0]))
        if pairs:
            print(f"  {task:<14} n={len(pairs):<3} mean swing {sum(pairs) / len(pairs):.3f}  "
                  f"(min {min(pairs):.3f}, max {max(pairs):.3f})")
    print("-" * 86)


def out_of_range(cells: list[dict]) -> None:
    """How often the normalised score leaves the interval it is read within."""
    vals = [(c, c["sufficiency"]) for c in cells if ok(c.get("sufficiency"))]
    below = [c for c, v in vals if v < 0]
    above = [c for c, v in vals if v > 1]
    print("\nMETRIC DIAGNOSTIC — sufficiency outside [0, 1]")
    print("-" * 86)
    print(f"  {len(vals)} scored cells · {len(below)} below 0 ({len(below) / len(vals):.1%}) "
          f"· {len(above)} above 1 ({len(above) / len(vals):.1%})")
    if below:
        by_corr: dict[str, int] = {}
        for c in below:
            by_corr[c["corruption"]] = by_corr.get(c["corruption"], 0) + 1
        worst = sorted(by_corr.items(), key=lambda kv: -kv[1])
        print("  below-zero cells by corruption: "
              + ", ".join(f"{k}={v}" for k, v in worst))
        print("  (sufficiency < 0 means keeping ONLY the circuit did worse than ablating")
        print("   everything — the score cannot be read as 'fraction of behaviour explained')")
    print("-" * 86)


def variance(cells: list[dict]) -> None:
    for response in ("sufficiency", "necessity"):
        d = variance_decomposition(cells, FACTORS, response=response)
        print("\n" + d.summary())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grid", default="outputs/faithfulness_grid/grid.json")
    args = ap.parse_args()

    path = REPO_ROOT / args.grid
    if not path.exists():
        sys.exit(f"No grid at {path}. Pass --grid <path> to analyse a new run.")
    grid = json.loads(path.read_text())
    cells = grid["cells"]
    print(f"Loaded {len(cells)} cells from {args.grid} "
          f"(n_pairs={grid.get('n_pairs')})")

    for v in grid.get("viability", []):
        if not v.get("usable", True):
            print(f"  !! {v['task']} was NOT usable on {v['model']}")

    scope_effect(cells)
    replication(cells)
    out_of_range(cells)
    variance(cells)


if __name__ == "__main__":
    main()
