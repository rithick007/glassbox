#!/usr/bin/env python3
"""Demo / validation — localise the IOI circuit by activation patching.

Indirect Object Identification (IOI) is the canonical mechanistic-interpretability
benchmark. Given "When Mary and John went to the store, John gave a drink to",
GPT-2 small correctly continues with " Mary" — the *indirect object*. Wang et al.
(2022) reverse-engineered the circuit responsible; the most famous components are
the **name-mover heads** (L9H9, L9H6, L10H0) that copy the indirect-object name
to the final position.

This script reproduces part of that result from scratch with our patching code:
it patches every attention head and shows that a few late-layer heads dominate.
Reproducing a published circuit is how we prove our tools are *correct*, not just
pretty.

Run it:
    python scripts/demo_ioi_patching.py
Outputs heatmaps to outputs/ioi/.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from glassbox.analysis.patching import (  # noqa: E402
    activation_patching_heads,
    activation_patching_resid,
)
from glassbox.session import Session  # noqa: E402

OUT = REPO_ROOT / "outputs" / "ioi"

# Clean and corrupt differ only by swapping the two names, so they tokenise to
# the same length and the answer flips from " Mary" to " John".
CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When John and Mary went to the store, Mary gave a drink to"
CORRECT = " Mary"   # indirect object of the CLEAN prompt
WRONG = " John"     # the subject (the distractor)

# Heads the IOI paper identifies as name movers — we check ours rediscovers them.
KNOWN_NAME_MOVERS = {(9, 9), (9, 6), (10, 0)}


def save_heatmap(result, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(6, len(result.col_labels) * 0.5), 6))
    im = ax.imshow(result.scores, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(result.col_labels)))
    ax.set_xticklabels(result.col_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(result.row_labels)))
    ax.set_yticklabels(result.row_labels, fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="recovery (1=restores clean)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Loading gpt2-small ...")
    session = Session.load("gpt2-small")
    print(f"Ready on {session.device}.\n")

    print(f"CLEAN  : {CLEAN!r}  -> expect {CORRECT!r}")
    print(f"CORRUPT: {CORRUPT!r}  -> expect {WRONG!r}\n")

    # --- Head patching: which heads carry the indirect-object info? ---
    print("Patching every attention head (144 forward passes) ...")
    head_res = activation_patching_heads(session, CLEAN, CORRUPT, CORRECT, WRONG)
    print(
        f"  clean logit diff   = {head_res.clean_logit_diff:+.2f}  (favours {CORRECT!r})"
    )
    print(
        f"  corrupt logit diff = {head_res.corrupt_logit_diff:+.2f}  (favours {WRONG!r})"
    )
    print("\n  Top heads by recovery score:")
    found = []
    for row, col, score in head_res.top(8):
        layer = int(row[1:])
        head = int(col[1:])
        tag = "  <-- known name-mover" if (layer, head) in KNOWN_NAME_MOVERS else ""
        found.append((layer, head))
        print(f"    {row}{col}  recovery={score:+.2f}{tag}")
    save_heatmap(head_res, "IOI — head activation patching", OUT / "ioi_head_patching.png")
    print(f"  saved {OUT / 'ioi_head_patching.png'}")

    rediscovered = KNOWN_NAME_MOVERS & set(found)
    print(
        f"\n  Validation: rediscovered {len(rediscovered)}/{len(KNOWN_NAME_MOVERS)} "
        f"known name-mover heads in the top 8: {sorted(rediscovered)}"
    )

    # --- Residual-stream patching: where/when does the info live? ---
    print("\nPatching the residual stream at every (layer, position) ...")
    resid_res = activation_patching_resid(session, CLEAN, CORRUPT, CORRECT, WRONG)
    save_heatmap(
        resid_res,
        "IOI — residual-stream activation patching",
        OUT / "ioi_resid_patching.png",
    )
    print(f"  saved {OUT / 'ioi_resid_patching.png'}")
    print("\nIOI patching demo complete.")


if __name__ == "__main__":
    main()
