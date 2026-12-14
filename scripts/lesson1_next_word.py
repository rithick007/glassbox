#!/usr/bin/env python3
"""Lesson 1 — A language model is a next-word-prediction machine.

This script proves the single most important idea behind GPT-style models:
at heart, the model does ONE thing — it looks at some text and guesses what
word comes next. Chat, translation, "reasoning" — all of it is built out of
this one move, repeated.

The script has two parts:

  Part A — Ask GPT-2 "what word comes next?" for a prompt, and show its
           top 10 guesses with how confident it is in each.

  Part B — Generate text one word at a time, so you can watch the
           predict -> append -> predict-again loop with your own eyes.

Run it:
    python scripts/lesson1_next_word.py

Then come back and change the PROMPT below to your own sentences.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project importable without `pip install -e .`
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from glassbox.model.loader import load_model  # noqa: E402

# ----------------------------------------------------------------------
# >>> THIS is the line to play with. Change it, re-run, see what happens.
# ----------------------------------------------------------------------
PROMPT = "The capital of France is"

# How many words Part B should generate.
N_WORDS_TO_GENERATE = 12


def show_top_predictions(model, prompt: str, k: int = 10) -> None:
    """Part A — print the model's top-k guesses for the next word."""
    print(f'\nPROMPT: "{prompt}"')
    print(f"GPT-2's top {k} guesses for the next word:\n")

    # 1. Turn the text into numbers ("tokens") the model understands.
    tokens = model.to_tokens(prompt)

    # 2. Run the model. It outputs a "logit" for every word in its vocabulary
    #    (~50,000 words). A logit is just a raw score: higher = more likely.
    with torch.no_grad():  # no_grad = we're only reading, not training
        logits = model(tokens)

    # 3. We only care about the prediction AFTER the last word of the prompt.
    last_word_logits = logits[0, -1]

    # 4. softmax turns those raw scores into probabilities that sum to 1.
    probs = last_word_logits.softmax(dim=-1)

    # 5. Pick the k highest-probability words and print them.
    top = probs.topk(k)
    for rank, (prob, token_id) in enumerate(zip(top.values, top.indices), start=1):
        word = model.to_string(token_id)
        bar = "#" * int(prob.item() * 50)  # a little text bar chart
        print(f"  {rank:>2}. {word!r:<14} {prob.item() * 100:5.1f}%  {bar}")


def generate_text(model, prompt: str, n_words: int) -> None:
    """Part B — generate text one word at a time, showing each pick."""
    print(f'\nGenerating {n_words} words, starting from: "{prompt}"\n')
    text = prompt

    for step in range(1, n_words + 1):
        tokens = model.to_tokens(text)
        with torch.no_grad():
            logits = model(tokens)
        # argmax = "just take the single most likely next word" (greedy).
        next_id = logits[0, -1].argmax()
        next_word = model.to_string(next_id)
        text += next_word
        print(f"  step {step:>2}: picked {next_word!r}  ->  {text!r}")

    print(f"\nFinal generated text:\n  {text!r}")


def main() -> None:
    print("Loading GPT-2 small (first run downloads ~500 MB, please wait) ...")
    model = load_model("gpt2-small")
    print("Model ready.")

    # Part A
    show_top_predictions(model, PROMPT, k=10)

    # Part B
    generate_text(model, PROMPT, N_WORDS_TO_GENERATE)

    print(
        "\nDone. The whole script was just one idea used over and over:\n"
        "  'given this text, what word is most likely next?'"
    )


if __name__ == "__main__":
    main()
