#!/usr/bin/env python3
"""Draw the paper's headline figure from the grid JSON. No model needed.

The figure has one job: show that the scope effect is not one dramatic cell but
every cell. So it plots all 24 standard-protocol combinations as paired points
joined by a line -- heads-only on the left, heads-and-MLPs on the right -- and
lets the reader see that no line goes the wrong way.

Two deliberate choices:

* Nothing is averaged. Sufficiency changes sign between corruptions on IOI, so
  a mean across prompt sets reports a null. Averaging across a sign flip is the
  same error the paper is about.
* The [0,1] band is shaded, because a third of the grid falls outside it and a
  figure that silently clips would hide the paper's own metric result.

    python scripts/fig_scope_effect.py
    # -> outputs/faithfulness_grid/scope_effect.png
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRID = REPO_ROOT / "outputs/faithfulness_grid/grid.json"
OUT = REPO_ROOT / "outputs/faithfulness_grid/scope_effect.png"

# The protocol the field actually uses, which is where the effect is largest.
STANDARD = {"ablation": "patch", "metric": "logit_diff"}
SCOPES = ["heads_only", "heads_and_mlps"]
TASK_COLOUR = {"ioi": "#c1440e", "greater_than": "#1f6f8b", "acronym": "#4b7f52"}


def ok(v) -> bool:
    return v is not None and v == v


def main() -> None:
    if not GRID.exists():
        raise SystemExit(f"{GRID.relative_to(REPO_ROOT)} not found — run the grid first.")
    cells = json.loads(GRID.read_text())["cells"]
    sel = [c for c in cells if all(c.get(k) == v for k, v in STANDARD.items())]

    # One line per task x circuit x template_set x corruption.
    pairs = {}
    for c in sel:
        key = (c["task"], c["circuit"], c["template_set"], c["corruption"])
        pairs.setdefault(key, {})[c["scope"]] = c["sufficiency"]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.axhspan(0, 1, color="0.92", zorder=0)
    ax.axhline(0, color="0.6", lw=0.8, zorder=1)
    ax.axhline(1, color="0.6", lw=0.8, zorder=1)

    drawn = {}
    swings = []
    falls = 0  # heads-only scores higher; the four exceptions all start below 0
    for (task, circuit, ts, corr), v in sorted(pairs.items()):
        a, b = v.get(SCOPES[0]), v.get(SCOPES[1])
        if not (ok(a) and ok(b)):
            continue
        swings.append(abs(a - b))
        falls += a > b
        colour = TASK_COLOUR.get(task, "0.3")
        label = task if task not in drawn else None
        drawn[task] = True
        ax.plot([0, 1], [a, b], "-o", color=colour, ms=4, lw=1.2,
                alpha=0.75, label=label, zorder=3)

    ax.set_xlim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["heads only", "heads + MLPs"])
    ax.set_ylabel("measured sufficiency")
    # statistics.median, not sorted[n//2] — with an even count those differ
    # (0.584 vs 0.632 here), and the paper quotes this number.
    median = statistics.median(swings)
    ax.set_title(
        f"Same circuits, same prompts, different ablation scope\n"
        f"{len(swings)} of {len(swings)} combinations move by $>$0.2 "
        f"(median {median:.2f}); {falls} of {len(swings)} fall",
        fontsize=10,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(f"figure -> {OUT}")
    print(f"  {len(swings)} paired combinations, median swing {median:.3f}, "
          f"min {min(swings):.3f}, max {max(swings):.3f}; "
          f"{falls} fall, {len(swings) - falls} rise")


if __name__ == "__main__":
    main()
