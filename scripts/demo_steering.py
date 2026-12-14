#!/usr/bin/env python3
"""Demo — feature steering: "Golden Gate GPT-2".

The full story in one script:

  1. DISCOVER a concept's feature: decompose a concept-rich prompt and grab the
     top SAE feature (e.g. the "San Francisco" feature).
  2. STEER an unrelated prompt by injecting that feature's direction, and watch
     the concept bleed into the model's output.

GPT-2 small is only 124M parameters, so don't expect Shakespeare — expect the
concept to *intrude* (Bay Area, the SF Chronicle, ...) in a way it never would
unsteered. That intrusion is the proof the feature is causal.

Run it:
    python scripts/demo_steering.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.sae import SAEBank, decompose  # noqa: E402
from glassbox.analysis.steering import steer  # noqa: E402
from glassbox.session import Session  # noqa: E402

# (concept prompt to mine the feature from, layer, neutral prompt to steer, strength)
EXPERIMENTS = [
    (
        "The Golden Gate Bridge in San Francisco",
        7,
        "My favorite thing to do on the weekend is",
        50.0,
    ),
    (
        "The patient was treated by the doctor at the hospital",
        8,
        "Yesterday I spent the whole afternoon",
        45.0,
    ),
]


def main() -> None:
    print("Loading gpt2-small ...")
    session = Session.load("gpt2-small")
    bank = SAEBank(session)
    print(f"Ready on {session.device}.\n")

    for concept_prompt, layer, neutral_prompt, strength in EXPERIMENTS:
        # 1. Discover the dominant feature for the concept.
        d = decompose(session, concept_prompt, layer, bank=bank, top_k=1, fetch_labels=True)
        feat = d.features[0]
        label = feat.label or f"feature #{feat.index}"

        print("=" * 72)
        print(f"CONCEPT : {concept_prompt!r}")
        print(f"FEATURE : L{layer} #{feat.index} — {label}")
        print(f"STEER   : {neutral_prompt!r}  (strength {strength})")
        print("-" * 72)

        r = steer(
            session,
            neutral_prompt,
            layer=layer,
            feature=feat.index,
            strength=strength,
            max_new_tokens=30,
            temperature=0.7,
            seed=1,
            bank=bank,
        )
        print(f"  baseline: {r.baseline_text}")
        print(f"  steered : {r.steered_text}")
        print()


if __name__ == "__main__":
    main()
