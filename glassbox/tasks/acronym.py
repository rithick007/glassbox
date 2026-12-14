"""Acronym prediction — a third task with a genuinely different mechanism.

The behaviour
-------------
    "The Federal Bureau of Investigation (FB" -> "I"

Given a multi-word name and the first letters of its acronym, predict the next
letter. Unlike IOI (copy a *token* attended to via repetition) and greater-than
(compare two *quantities*), this requires extracting a sub-token feature — the
initial character of a word several positions back — and emitting it as a
standalone token. Three mechanisms, three tasks: if a faithfulness verdict
moves the same way on all three, the instability belongs to the methodology.

Why this task and not attribute binding
---------------------------------------
An attribute-binding task ("the red box and the blue cup ... the cup was")
was implemented first, as a deliberately *undocumented* behaviour. GPT-2 small
performs it at chance (accuracy 0.50, separation +0.20 over 32 pairs), so no
circuit claim about it could mean anything, and it was removed rather than
reported. Acronyms replace it because the model demonstrably can do them
(accuracy 1.00, logit difference +9.0). The episode is why
:func:`~glassbox.tasks.base.screen_task` runs before every experiment.

Corruptions
-----------
* ``letter`` — replace the final word with one starting from a different
  letter, so the correct answer changes while the syntax is untouched. The
  patching corruption.
* ``shuffle`` — replace the final word with one drawn from an unrelated pool,
  which removes the semantic coherence of the name as well as the letter. A
  deliberately *stronger* corruption, so corruption strength is sweepable here
  as it is for greater-than.
"""

from __future__ import annotations

import random

from glassbox.tasks.base import PromptPair, aligned

# Institution-flavoured words grouped by initial. Keeping several per letter is
# what lets the corruption change the answer without changing anything else.
WORDS_BY_LETTER: dict[str, list[str]] = {
    "A": ["American", "Atlantic", "Advanced", "Applied"],
    "B": ["British", "Bureau", "Business", "Broadcasting"],
    "C": ["Central", "Council", "Certified", "Commercial"],
    "D": ["Department", "Digital", "Defence", "Development"],
    "E": ["European", "Enterprise", "Electric", "Educational"],
    "F": ["Federal", "Financial", "Foundation", "Forestry"],
    "G": ["General", "Global", "Government", "Geological"],
    "I": ["International", "Industrial", "Institute", "Insurance"],
    "M": ["Ministry", "Medical", "Municipal", "Maritime"],
    "N": ["National", "Northern", "Nuclear", "Natural"],
    "P": ["Public", "Professional", "Provincial", "Planning"],
    "R": ["Regional", "Research", "Royal", "Railway"],
    "S": ["Society", "Standard", "Southern", "Scientific"],
    "T": ["Technical", "Transport", "Trading", "Territorial"],
    "U": ["United", "Universal", "Urban", "Utility"],
    "W": ["Western", "Welfare", "Wildlife", "Working"],
}

CANONICAL_TEMPLATES: list[str] = [
    "The {w1} {w2} {w3} ({l1}{l2}",
    "the {w1} {w2} {w3} ({l1}{l2}",
]

# Held-out phrasings for the distribution-shift axis.
PARAPHRASE_TEMPLATES: list[str] = [
    "He works for the {w1} {w2} {w3} ({l1}{l2}",
    "According to the {w1} {w2} {w3} ({l1}{l2}",
]

TEMPLATE_SETS: dict[str, list[str]] = {
    "canonical": CANONICAL_TEMPLATES,
    "paraphrase": PARAPHRASE_TEMPLATES,
}


class AcronymTask:
    """Emit the next letter of a three-word name's acronym."""

    name = "acronym"
    template_sets = ("canonical", "paraphrase")
    corruptions = ("letter", "shuffle")

    def generate(
        self,
        session,
        n: int = 32,
        *,
        template_set: str = "canonical",
        corruption: str = "letter",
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

        # Keep only letters whose capital form is a single token (the answer)
        # and which have at least two words (so the corruption has somewhere to
        # go without changing the letter by accident).
        letters = [
            L
            for L, words in WORDS_BY_LETTER.items()
            if len(words) >= 2 and _is_single_token(session, L)
        ]
        if len(letters) < 4:
            raise ValueError(
                f"acronym needs >=4 single-token capital letters for this "
                f"tokenizer; got {len(letters)}."
            )

        templates = TEMPLATE_SETS[template_set]
        rng = random.Random(seed)
        pairs: list[PromptPair] = []
        attempts = 0
        while len(pairs) < n and attempts < n * 40:
            attempts += 1
            l1, l2, l3, l_other = rng.sample(letters, 4)
            w1 = rng.choice(WORDS_BY_LETTER[l1])
            w2 = rng.choice(WORDS_BY_LETTER[l2])
            w3 = rng.choice(WORDS_BY_LETTER[l3])
            template = rng.choice(templates)

            clean = template.format(w1=w1, w2=w2, w3=w3, l1=l1, l2=l2)
            if corruption == "letter":
                # Same shape, different third word -> different answer letter.
                w3_corrupt = rng.choice(WORDS_BY_LETTER[l_other])
            else:
                # Break the name's coherence as well as the letter.
                pool = [w for L in letters if L != l3 for w in WORDS_BY_LETTER[L]]
                w3_corrupt = rng.choice(pool)
            corrupt = template.format(w1=w1, w2=w2, w3=w3_corrupt, l1=l1, l2=l2)

            pair = PromptPair(
                clean=clean, corrupt=corrupt, correct=l3, wrong=l_other
            )
            if pair.correct == pair.wrong:
                continue
            if not aligned(session, pair.clean, pair.corrupt):
                continue
            pairs.append(pair)

        if len(pairs) < n:
            raise RuntimeError(
                f"only generated {len(pairs)}/{n} aligned acronym pairs — check "
                "that the institution words tokenise to equal length."
            )
        return pairs

    def reference_circuit(self, model_name: str) -> list | None:
        """No head-level reference is asserted here.

        García-Carrasco et al. (2024) analyse three-letter acronym prediction in
        GPT-2 small and identify a small set of "letter-mover" heads, but their
        prompt format differs from ours and transcribing their head indices as
        if they applied to this distribution would be a fabricated reference.
        Agreement scoring is therefore unavailable for this task, and results
        rest on measured faithfulness alone.
        """
        return None


def _is_single_token(session, text: str) -> bool:
    try:
        session.to_single_token(text)
        return True
    except ValueError:
        return False


TASK = AcronymTask()


def generate_acronym_pairs(session, n: int = 32, **kwargs) -> list[PromptPair]:
    """Module-level convenience wrapper mirroring ``generate_ioi_pairs``."""
    return TASK.generate(session, n, **kwargs)
