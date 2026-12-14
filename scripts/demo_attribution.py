#!/usr/bin/env python3
"""Demo — "Why did you say that?": attribute a prediction to its causes.

For the IOI prompt, the model predicts " Mary". This script decomposes that
single logit into the exact contributions of every attention head and MLP, so
you can see the name-mover heads doing the work — and (optionally) overlays the
human concepts the SAE finds active at the moment of decision.

Run it:
    python scripts/demo_attribution.py
    python scripts/demo_attribution.py --prompt "The capital of France is" --concept-layer 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.attribution import explain_token  # noqa: E402
from glassbox.analysis.sae import SAEBank  # noqa: E402
from glassbox.session import Session  # noqa: E402

DEFAULT_PROMPT = "When Mary and John went to the store, John gave a drink to"


def main() -> None:
    parser = argparse.ArgumentParser(description="Token attribution demo.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--token", default=None, help="Token to explain, e.g. ' Mary'")
    parser.add_argument(
        "--concept-layer",
        type=int,
        default=9,
        help="Layer to read SAE concepts from (set -1 to skip).",
    )
    args = parser.parse_args()

    print("Loading gpt2-small ...")
    session = Session.load("gpt2-small")
    bank = SAEBank(session)
    print(f"Ready on {session.device}.\n")

    concept_layer = None if args.concept_layer < 0 else args.concept_layer
    explanation = explain_token(
        session,
        args.prompt,
        token=args.token,
        concept_layer=concept_layer,
        bank=bank,
    )
    print(explanation.as_text())


if __name__ == "__main__":
    main()
