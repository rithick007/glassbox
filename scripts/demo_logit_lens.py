#!/usr/bin/env python3
"""Demo — the logit lens: watch GPT-2 make up its mind, layer by layer.

Run it:
    python scripts/demo_logit_lens.py
    python scripts/demo_logit_lens.py --prompt "The Eiffel Tower is in" --target " Paris"

What you'll see
---------------
For each depth (embedding, then after every layer) we print the model's current
top guess for the next word. With ``--target`` we also track one specific word's
probability and rank, so you can literally watch it climb from "ignored" to
"the answer" somewhere in the middle layers — that's the model committing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.logit_lens import logit_lens  # noqa: E402
from glassbox.session import Session  # noqa: E402

# (prompt, target word to track). Targets are single tokens with a leading space.
EXAMPLES = [
    ("The Eiffel Tower is located in the city of", " Paris"),
    ("When Mary and John went to the store, John gave a drink to", " Mary"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Logit lens demo.")
    parser.add_argument("--model", default="gpt2-small")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--target", default=None, help="Word to track, e.g. ' Paris'")
    args = parser.parse_args()

    print(f"Loading {args.model} ...")
    session = Session.load(args.model)
    print(f"Ready on {session.device}.\n")

    examples = (
        [(args.prompt, args.target)] if args.prompt else EXAMPLES
    )

    for prompt, target in examples:
        print("=" * 70)
        print(f"PROMPT : {prompt!r}")
        if target:
            print(f"TARGET : {target!r}  (watch its probability rise)")
        print("=" * 70)
        result = logit_lens(session, prompt, target=target)
        print(result.as_table())
        print()


if __name__ == "__main__":
    main()
