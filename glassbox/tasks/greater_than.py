"""Greater-than — a second task with a documented circuit (Hanna et al. 2023).

The behaviour
-------------
    "The war lasted from the year 1732 to the year 17" -> "45", "68", ...

The model must continue with a two-digit year *greater than* the start year.
This is a genuinely different computation from IOI: IOI is name copying driven
by attention to a repeated token, whereas greater-than requires comparing two
numeric quantities. If a faithfulness verdict is unstable in the same way on
both, that instability is a property of the *methodology*, not of IOI.

Relationship to the published task
----------------------------------
Hanna, Liu & Variengien (2023) score this with a probability difference over
the *sets* of valid and invalid year completions. This engine's behavioural
metric is a logit difference between two specific tokens, so we sample one
valid and one invalid year per prompt instead. That is a strictly weaker
readout — it measures preference between two representatives rather than two
distributions — and the price is stated here rather than buried: an
implementation that matches the original set-based metric would need the metric
layer to accept token *sets*, which is future work. The task is still a valid
second data point for the stress test, and the circuit it recovers is
comparable to the published one.

Corruptions
-----------
* ``01`` — replace the start year with ``01`` (the standard corruption: with a
  minimal start year, essentially every continuation is valid, so the
  constraint disappears).
* ``random`` — replace it with a different arbitrary year, a *weaker*
  corruption that leaves a constraint in place but changes which one. Included
  deliberately: corruption strength is itself an experimenter degree of
  freedom, and this task is where we can vary it cleanly.
"""

from __future__ import annotations

import random

from glassbox.tasks.base import PromptPair, aligned

NOUNS: list[str] = [
    "war", "siege", "drought", "famine", "voyage", "expedition",
    "blockade", "festival", "epidemic", "revolt", "truce", "trial",
]

CANONICAL_TEMPLATES: list[str] = [
    "The {noun} lasted from the year 17{YY} to the year 17",
    "The {noun} began in the year 17{YY} and ended in the year 17",
    "The {noun} ran from 17{YY} until the year 17",
]

# Held-out phrasings for the distribution-shift axis of the stress test.
PARAPHRASE_TEMPLATES: list[str] = [
    "Records show the {noun} stretched from 17{YY} to the year 17",
    "Historians date the {noun} between 17{YY} and the year 17",
    "According to the archive, the {noun} spanned 17{YY} through the year 17",
]

TEMPLATE_SETS: dict[str, list[str]] = {
    "canonical": CANONICAL_TEMPLATES,
    "paraphrase": PARAPHRASE_TEMPLATES,
}

# Start years are kept away from both ends so there is always room for a valid
# answer above and an invalid one below.
MIN_START, MAX_START = 20, 79


class GreaterThanTask:
    """Numeric comparison: continue a year range with a later year."""

    name = "greater_than"
    template_sets = ("canonical", "paraphrase")
    corruptions = ("01", "random")

    def generate(
        self,
        session,
        n: int = 32,
        *,
        template_set: str = "canonical",
        corruption: str = "01",
        seed: int = 0,
    ) -> list[PromptPair]:
        if template_set not in TEMPLATE_SETS:
            raise ValueError(
                f"template_set must be one of {list(TEMPLATE_SETS)}, got {template_set!r}"
            )
        if corruption not in self.corruptions:
            raise ValueError(
                f"corruption must be one of {self.corruptions}, got {corruption!r}"
            )

        templates = TEMPLATE_SETS[template_set]
        # Two-digit strings the tokenizer keeps whole. GPT-2 has single tokens
        # for most of "00".."99", but not all, and Pythia differs — so validate.
        years = [
            f"{i:02d}"
            for i in range(0, 100)
            if _is_single_token(session, f"{i:02d}")
        ]
        year_set = set(years)
        if len(years) < 40:
            raise ValueError(
                f"only {len(years)} two-digit years are single tokens for this "
                "tokenizer — greater_than needs a dense year vocabulary."
            )

        rng = random.Random(seed)
        pairs: list[PromptPair] = []
        attempts = 0
        while len(pairs) < n and attempts < n * 40:
            attempts += 1
            start = rng.randint(MIN_START, MAX_START)
            if f"{start:02d}" not in year_set:
                continue
            higher = [y for y in years if int(y) > start]
            lower = [y for y in years if int(y) < start]
            if not higher or not lower:
                continue

            template = rng.choice(templates)
            noun = rng.choice(NOUNS)
            clean = template.format(noun=noun, YY=f"{start:02d}")

            if corruption == "01":
                corrupt = template.format(noun=noun, YY="01")
            else:
                other = rng.choice([y for y in years if abs(int(y) - start) > 10])
                corrupt = template.format(noun=noun, YY=other)

            pair = PromptPair(
                clean=clean,
                corrupt=corrupt,
                correct=rng.choice(higher),  # a valid continuation
                wrong=rng.choice(lower),     # an invalid one
            )
            if not aligned(session, pair.clean, pair.corrupt):
                continue
            pairs.append(pair)

        if len(pairs) < n:
            raise RuntimeError(
                f"only generated {len(pairs)}/{n} aligned greater_than pairs — "
                "check the tokenizer's coverage of two-digit numbers."
            )
        return pairs

    def reference_circuit(self, model_name: str) -> list | None:
        """Hanna et al. (2023) report this circuit for GPT-2 small.

        Given as attention heads only; the published circuit also assigns a
        central role to MLPs (notably MLP 8–11), which this engine can now
        ablate but which the paper does not enumerate head-wise. Treat this as
        a partial reference for agreement scoring, not a target.
        """
        if model_name in ("gpt2", "gpt2-small"):
            return [
                ("head", 9, 1), ("head", 8, 11), ("head", 8, 8),
                ("head", 7, 10), ("head", 6, 9), ("head", 5, 5),
                ("mlp", 8, -1), ("mlp", 9, -1), ("mlp", 10, -1), ("mlp", 11, -1),
            ]
        return None


def _is_single_token(session, text: str) -> bool:
    try:
        session.to_single_token(text)
        return True
    except ValueError:
        return False


TASK = GreaterThanTask()


def generate_greater_than_pairs(session, n: int = 32, **kwargs) -> list[PromptPair]:
    """Module-level convenience wrapper mirroring ``generate_ioi_pairs``."""
    return TASK.generate(session, n, **kwargs)
