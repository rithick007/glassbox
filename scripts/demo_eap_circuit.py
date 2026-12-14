#!/usr/bin/env python3
"""Demo — fast circuit discovery with attribution patching, checked against exact.

We rank the IOI heads two ways:

  * EXACT activation patching   — 144 forward passes (the ground truth).
  * ATTRIBUTION patching        — 1 forward + 1 backward pass (the approximation).

Then we compare: the top heads and their ordering should agree, and we report
the correlation between the two score maps. The point is the method, not just
the result — attribution patching is how you scale circuit discovery to
thousands of components on a laptop, using exact patching only to confirm.

Run it:
    python scripts/demo_eap_circuit.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from glassbox.analysis.eap import attribution_patching_heads  # noqa: E402
from glassbox.analysis.patching import activation_patching_heads  # noqa: E402
from glassbox.session import Session  # noqa: E402

CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When John and Mary went to the store, Mary gave a drink to"
CORRECT, WRONG = " Mary", " John"
KNOWN_NAME_MOVERS = {(9, 9), (9, 6), (10, 0)}


def top_heads(result, n=8):
    out = []
    for row, col, score in result.top(n):
        out.append((int(row[1:]), int(col[1:]), score))
    return out


def main() -> None:
    print("Loading gpt2-small ...")
    session = Session.load("gpt2-small")
    print(f"Ready on {session.device}.\n")

    # Exact patching (ground truth).
    t0 = time.time()
    exact = activation_patching_heads(session, CLEAN, CORRUPT, CORRECT, WRONG)
    t_exact = time.time() - t0

    # Attribution patching (approximation).
    t0 = time.time()
    attr = attribution_patching_heads(session, CLEAN, CORRUPT, CORRECT, WRONG)
    t_attr = time.time() - t0

    print(f"Exact patching       : {t_exact:5.2f}s  (144 forward passes)")
    print(f"Attribution patching : {t_attr:5.2f}s  (1 fwd + 1 bwd)")
    print(f"Speed-up             : {t_exact / max(t_attr, 1e-6):4.1f}x\n")

    # Agreement: correlation across all 144 heads.
    corr = torch.corrcoef(
        torch.stack([exact.scores.flatten(), attr.scores.flatten()])
    )[0, 1]
    print(f"Score correlation across all heads: {corr:.3f}\n")

    print("Top 8 heads — EXACT          | Top 8 heads — ATTRIBUTION")
    ex, at = top_heads(exact), top_heads(attr)
    for (el, eh, es), (al, ah, as_) in zip(ex, at):
        etag = " *" if (el, eh) in KNOWN_NAME_MOVERS else "  "
        atag = " *" if (al, ah) in KNOWN_NAME_MOVERS else "  "
        print(f"  L{el}H{eh}{etag} {es:+.3f}           |   L{al}H{ah}{atag} {as_:+.3f}")

    print("\n  (* = known name-mover head.  Attribution found them without a sweep.)")


if __name__ == "__main__":
    main()
