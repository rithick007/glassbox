#!/usr/bin/env python3
"""Demo — ablation + faithfulness scoring on the IOI circuit.

Two things happen here:

1. **Ablation**: we lesion the name-mover heads and watch GPT-2 lose its
   ability to pick the indirect object — the logit difference for " Mary"
   collapses. This is the causal proof that those heads do the job.

2. **Faithfulness**: we score the small circuit {L9H9, L9H6, L10H0} for how
   *sufficient* and *necessary* it is. This is the rigorous step — instead of
   asserting "these are the heads", we measure how much of the behaviour they
   account for.

Run it:
    python scripts/demo_ablation_faithfulness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.ablation import ablate_heads  # noqa: E402
from glassbox.analysis.faithfulness import circuit_faithfulness  # noqa: E402
from glassbox.session import Session  # noqa: E402

CLEAN = "When Mary and John went to the store, John gave a drink to"
CORRUPT = "When John and Mary went to the store, Mary gave a drink to"
CORRECT = " Mary"
WRONG = " John"

NAME_MOVERS = [(9, 9), (9, 6), (10, 0)]


def show_top(label, pairs):
    inline = ", ".join(f"{t!r} {p*100:.1f}%" for t, p in pairs[:3])
    print(f"    {label:<22} {inline}")


def main() -> None:
    print("Loading gpt2-small ...")
    session = Session.load("gpt2-small")
    print(f"Ready on {session.device}.\n")

    print(f"PROMPT: {CLEAN!r}\n")

    # --- 1. Ablate the name-mover heads (mean vs zero) ---
    print("ABLATION — lesion the name-mover heads", NAME_MOVERS)
    for mode in ("mean", "zero"):
        res = ablate_heads(
            session, CLEAN, NAME_MOVERS, mode=mode, correct=CORRECT, wrong=WRONG
        )
        print(f"  [{mode} ablation]")
        show_top("before (intact):", res.baseline_top)
        show_top("after (lesioned):", res.ablated_top)
        print(
            f"    logit diff {CORRECT!r}-{WRONG!r}: "
            f"{res.logit_diff_before:+.2f}  ->  {res.logit_diff_after:+.2f}  "
            f"(drop {res.logit_diff_drop:+.2f})"
        )
    print(
        "    Note: the drop is modest because GPT-2 self-repairs — when the main\n"
        "    name movers are removed, 'backup name-mover' heads partly take over.\n"
        "    This compensation is itself a celebrated IOI finding (Wang et al.).\n"
    )

    # --- 2. Faithfulness of the circuit ---
    print("FAITHFULNESS — is {L9H9, L9H6, L10H0} the circuit?")
    fr = circuit_faithfulness(session, CLEAN, CORRUPT, CORRECT, WRONG, NAME_MOVERS)
    print("   ", fr.summary().replace("\n", "\n    "))
    print(
        "\n    Reading: sufficiency = how much these 3 heads alone reproduce the\n"
        "    behaviour; necessity = how much it breaks without them. (3 heads is a\n"
        "    deliberately tiny circuit — the full IOI circuit has ~26 heads, so\n"
        "    expect partial scores. Try adding more heads and watch them rise.)"
    )

    # --- 3. Show that a bigger circuit scores higher ---
    bigger = NAME_MOVERS + [(8, 10), (7, 3), (7, 9), (8, 6), (10, 6), (10, 10), (11, 10)]
    fr2 = circuit_faithfulness(session, CLEAN, CORRUPT, CORRECT, WRONG, bigger)
    print(
        f"\n    With {len(bigger)} heads: sufficiency={fr2.sufficiency:.2f}, "
        f"necessity={fr2.necessity:.2f}  (vs 3 heads: "
        f"suff={fr.sufficiency:.2f}, nec={fr.necessity:.2f})"
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
