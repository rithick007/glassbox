"""IOI prompt-set generator — the task distribution behind the faithfulness work.

Why a *generator* and not two hardcoded strings
-----------------------------------------------
Almost every demo of the IOI circuit (ours included, until now) scores a single
clean/corrupt prompt pair. But a circuit is a claim about a *distribution* of
prompts, and Miller et al. (2024) showed faithfulness verdicts move a lot with
evaluation choices. So the research-grade engine needs many sampled pairs:
templates × names × objects × places, with means and confidence intervals
computed over the sample.

The IOI task (Wang et al. 2022)
-------------------------------
    "When Mary and John went to the store, John gave a drink to" → " Mary"

The model must pick the **indirect object** (Mary, the name that appears once)
over the **subject** (John, the name that appears twice). Two standard
corruptions break the signal:

* ``swap`` — exchange the two names in the opening clause, so the roles flip
  and the correct answer becomes the other name. Used for activation patching
  (the "clean vs corrupt" difference is exactly "which name is the IO?").
* ``abc``  — replace the second occurrence of the subject with a third name, so
  *no* name repeats and the "repeated name" signal disappears entirely.
  This is Wang et al.'s ABC dataset, the standard corruption for mean/resample
  ablation baselines.

Every generated pair is checked to tokenise to equal length (patching is
position-aligned), and all names are verified to be single tokens *for the
session's tokenizer* — so the same generator works for GPT-2 and Pythia.
"""

from __future__ import annotations

import random

from glassbox.session import Session
from glassbox.tasks.base import PromptPair, single_token_words

# Names that are single tokens (with a leading space) for GPT-2; the generator
# re-validates against the actual tokenizer, so extra names are harmless.
NAMES: list[str] = [
    "Mary", "John", "Tom", "James", "Dan", "Martin", "Amy", "Scott",
    "Andrew", "Alice", "Bob", "Sarah", "Michael", "Paul", "Mark", "Kevin",
    "Laura", "Anna", "Peter", "Emily", "Ryan", "Jack", "Steve", "Rachel",
]

PLACES: list[str] = ["store", "park", "school", "office", "restaurant", "garden", "station", "hospital"]
OBJECTS: list[str] = ["drink", "book", "ring", "snack", "apple", "necklace", "basketball", "computer"]

# The canonical template family (Wang et al. style). {A} = indirect object
# (appears once, is the answer), {B} = subject (appears twice).
#
# Both orderings are present on purpose. Every template below appears twice:
# once as ABB (the answer is the *first*-mentioned name) and once as BAB (the
# answer is the *second*). Wang et al. (2022) balance these for a reason — with
# only the ABB order, a model that ignores the task entirely and always emits
# the first name it saw scores 100%, and every circuit "explaining" that
# behaviour is really explaining a positional heuristic. We hit exactly this
# failure while screening a candidate binding task, where a model scored 0.98
# with the answer in position one and 0.02 with it in position two. Balancing
# makes the shortcut worth chance, so accuracy above chance means the model is
# actually resolving the indirect object.
_ABB_CANONICAL: list[str] = [
    "When {A} and {B} went to the {place}, {B} gave a {object} to",
    "When {A} and {B} got home from the {place}, {B} handed a {object} to",
    "Then, {A} and {B} were working at the {place}. {B} decided to give a {object} to",
    "After {A} and {B} left the {place}, {B} offered a {object} to",
]

_ABB_PARAPHRASE: list[str] = [
    "Yesterday {A} and {B} met at the {place}, and later {B} brought a {object} to",
    "While {A} and {B} waited at the {place}, {B} quietly passed a {object} to",
    "Once {A} and {B} arrived at the {place}, {B} promised to hand the {object} to",
    "Because {A} and {B} stayed at the {place} so long, {B} finally gave the {object} to",
]


def _flip_order(template: str) -> str:
    """ABB -> BAB: swap only the opening clause, leaving the actor as {B}.

    The result names {B} first and {A} second, so the answer ({A}) is now the
    second name mentioned while the task is unchanged.
    """
    return template.replace("{A} and {B}", "{B} and {A}", 1)


CANONICAL_TEMPLATES: list[str] = _ABB_CANONICAL + [
    _flip_order(t) for t in _ABB_CANONICAL
]

# Held-out phrasings for the distribution-shift axis of the stress test: same
# task, sentences the canonical set never produces.
PARAPHRASE_TEMPLATES: list[str] = _ABB_PARAPHRASE + [
    _flip_order(t) for t in _ABB_PARAPHRASE
]

TEMPLATE_SETS: dict[str, list[str]] = {
    "canonical": CANONICAL_TEMPLATES,
    "paraphrase": PARAPHRASE_TEMPLATES,
}


def single_token_names(session: Session, pool: list[str] | None = None) -> list[str]:
    """Filter the name pool to names this session's tokenizer keeps whole."""
    return single_token_words(session, pool or NAMES)


def generate_ioi_pairs(
    session: Session,
    n: int = 32,
    *,
    template_set: str = "canonical",
    corruption: str = "swap",
    seed: int = 0,
) -> list[PromptPair]:
    """Sample ``n`` validated IOI prompt pairs.

    Args:
        template_set: ``"canonical"`` or ``"paraphrase"`` (distribution shift).
        corruption: ``"swap"`` (roles flip; for patching) or ``"abc"`` (third
            name; the ablation-baseline corruption).
        seed: RNG seed — the same seed always yields the same prompt set, which
            is what makes the experiment grid reproducible.

    Returns:
        A list of :class:`PromptPair` whose clean and corrupt sides tokenise to
        the same length. Raises if the template set or corruption is unknown.
    """
    if template_set not in TEMPLATE_SETS:
        raise ValueError(f"template_set must be one of {list(TEMPLATE_SETS)}, got {template_set!r}")
    if corruption not in ("swap", "abc"):
        raise ValueError(f"corruption must be 'swap' or 'abc', got {corruption!r}")

    templates = TEMPLATE_SETS[template_set]
    names = single_token_names(session)
    if len(names) < 3:
        raise ValueError("Fewer than 3 single-token names available for this tokenizer.")

    rng = random.Random(seed)
    pairs: list[PromptPair] = []
    attempts = 0
    while len(pairs) < n and attempts < n * 20:
        attempts += 1
        template = rng.choice(templates)
        a, b, c = rng.sample(names, 3)
        place, obj = rng.choice(PLACES), rng.choice(OBJECTS)

        clean = template.format(A=a, B=b, place=place, object=obj)
        if corruption == "swap":
            # Swap the opening-clause names: the subject/IO roles flip.
            corrupt = template.format(A=b, B=a, place=place, object=obj)
        else:
            # ABC: keep "A and B" in the opening clause, but a *third* name acts
            # in the second clause, so no name repeats. {B} appears twice in the
            # template; mark both, then fill the first with B and the second
            # (the acting subject) with C.
            marked = template.format(A=a, B="￿", place=place, object=obj)
            corrupt = marked.replace("￿", b, 1).replace("￿", c, 1)

        pair = PromptPair(clean=clean, corrupt=corrupt, correct=f" {a}", wrong=f" {b}")

        # Position-aligned methods require equal token counts; verify.
        if session.model.to_tokens(pair.clean).shape != session.model.to_tokens(pair.corrupt).shape:
            continue
        pairs.append(pair)

    if len(pairs) < n:
        raise RuntimeError(f"Only generated {len(pairs)}/{n} aligned pairs — check the name pool.")
    return pairs


class IOITask:
    """Indirect Object Identification — the field's reference behaviour."""

    name = "ioi"
    template_sets = ("canonical", "paraphrase")
    corruptions = ("swap", "abc")

    def generate(
        self,
        session: Session,
        n: int = 32,
        *,
        template_set: str = "canonical",
        corruption: str = "swap",
        seed: int = 0,
    ) -> list[PromptPair]:
        return generate_ioi_pairs(
            session, n, template_set=template_set, corruption=corruption, seed=seed
        )

    def reference_circuit(self, model_name: str) -> list | None:
        """The circuit of Wang et al. (2022) for GPT-2 small, by functional group.

        Heads are as published. The MLPs are *not* enumerated in the paper's
        head-level diagram, so they are omitted here rather than guessed —
        which means agreement scores against this reference are head-level even
        though the engine now ablates MLPs too.
        """
        if model_name not in ("gpt2", "gpt2-small"):
            return None
        return [
            # name movers + backup name movers
            ("head", 9, 9), ("head", 9, 6), ("head", 10, 0), ("head", 10, 10),
            ("head", 10, 6), ("head", 10, 2), ("head", 10, 1), ("head", 11, 2),
            ("head", 9, 7), ("head", 9, 0), ("head", 11, 9),
            # negative name movers
            ("head", 10, 7), ("head", 11, 10),
            # S-inhibition
            ("head", 7, 3), ("head", 7, 9), ("head", 8, 6), ("head", 8, 10),
            # induction
            ("head", 5, 5), ("head", 5, 8), ("head", 5, 9), ("head", 6, 9),
            # duplicate token
            ("head", 0, 1), ("head", 0, 10), ("head", 3, 0),
            # previous token
            ("head", 2, 2), ("head", 4, 11),
        ]


TASK = IOITask()
