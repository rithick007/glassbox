#!/usr/bin/env python3
"""Demo — read the model's mind in human concepts using a Sparse Autoencoder.

Instead of 768 muddy, polysemantic neurons, an SAE gives us tens of thousands of
clean, monosemantic *features*. This script shows the top features firing at the
last token of a prompt, with their human-readable Neuronpedia descriptions.

The first run downloads the pretrained SAE for the chosen layer (~300 MB) and
caches it; later runs are fast.

Run it:
    python scripts/demo_sae_features.py
    python scripts/demo_sae_features.py --prompt "I wrote a function in Python" --layer 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.sae import SAEBank, decompose  # noqa: E402
from glassbox.session import Session  # noqa: E402

EXAMPLES = [
    ("The Golden Gate Bridge is a famous landmark in San Francisco", 7),
    ("def add(a, b):\n    return a", 6),
    ("The patient was prescribed medication by the doctor", 8),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="SAE feature decomposition demo.")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--layer", type=int, default=7)
    parser.add_argument(
        "--no-labels", action="store_true", help="Skip Neuronpedia label lookup."
    )
    args = parser.parse_args()

    print("Loading gpt2-small ...")
    session = Session.load("gpt2-small")
    bank = SAEBank(session)
    print(f"Ready on {session.device}.\n")

    examples = [(args.prompt, args.layer)] if args.prompt else EXAMPLES

    for prompt, layer in examples:
        print("=" * 70)
        print(f"PROMPT: {prompt!r}")
        print(f"Reading layer {layer}'s residual stream at the last token ...")
        d = decompose(
            session, prompt, layer, bank=bank, top_k=8, fetch_labels=not args.no_labels
        )
        print(d.as_table())
        print()


if __name__ == "__main__":
    main()
