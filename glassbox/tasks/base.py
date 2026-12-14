"""Tasks — the behaviours whose circuits we explain, and whether the model has one.

Why a task abstraction
----------------------
The first version of this project had exactly one task, IOI, hardcoded. That is
the single biggest threat to the research claim: "circuit-faithfulness verdicts
are unstable under experimenter choices", evidenced on one task in one model,
is an anecdote about IOI. Every axis of the stress-test grid — metric,
ablation, prompt distribution, model — is a *within-task* axis, so none of them
can tell you whether the instability generalises. Task is the axis that can.

The standard IOI circuit is widely documented, so an agent may recall it
from pretraining. The agent benchmark includes a control without causal
measurement tools to estimate the contribution of those tools.

Task viability screening
------------------------
A faithfulness score on a task the model cannot do is meaningless: if the model
is at chance, "the behaviour" is noise and every circuit explains it equally
badly. Papers rarely report this. :func:`screen_task` does, and every
experiment runner here calls it before scoring anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import torch


@dataclass(frozen=True)
class PromptPair:
    """One clean/corrupt prompt pair with its single-token answer words.

    ``correct``/``wrong`` are the answers *for the clean prompt* (leading space
    included, as they appear mid-sentence). The behaviour metric is always
    measured with respect to these two tokens, on whichever run.
    """

    clean: str
    corrupt: str
    correct: str
    wrong: str


@runtime_checkable
class Task(Protocol):
    """A behaviour with a sampleable clean/corrupt prompt distribution.

    Implementations own their vocabulary and templates. The contract every
    experiment relies on: generated pairs tokenise to equal length (so
    position-aligned patching is valid), answers are single tokens for the
    session's tokenizer, and a given seed always yields the same set.
    """

    name: str
    template_sets: tuple[str, ...]
    corruptions: tuple[str, ...]

    def generate(
        self,
        session,
        n: int,
        *,
        template_set: str = ...,
        corruption: str = ...,
        seed: int = 0,
    ) -> list[PromptPair]:
        """Sample ``n`` validated, position-aligned prompt pairs."""
        ...

    def reference_circuit(self, model_name: str) -> list | None:
        """The literature's circuit for this task/model, if one exists.

        ``None`` means the task is uncharacterised — which is the point of
        having such a task, not a gap to be filled in.
        """
        ...


@dataclass
class TaskViability:
    """Can the model do this task at all, and how strongly?

    Attributes:
        accuracy: Fraction of clean prompts where the correct answer beats the
            wrong one. At ~0.5 the model is guessing and no circuit claim about
            this task means anything.
        mean_logit_diff: Mean ``logit(correct) - logit(wrong)`` on clean prompts.
        mean_corrupt_logit_diff: The same on corrupt prompts. A good corruption
            drives this to zero or negative — if it doesn't, the "clean vs
            corrupt" contrast isn't isolating the behaviour and every patching
            result computed from it is measuring the wrong thing.
        top1_rate: How often the correct answer is the model's actual argmax —
            a stricter bar than beating one distractor.
        separation: ``mean_logit_diff - mean_corrupt_logit_diff``, the size of
            the effect every causal experiment normalises by. A small
            separation means a noisy denominator and unstable scores.
    """

    task: str
    model: str
    n_pairs: int
    accuracy: float
    mean_logit_diff: float
    mean_corrupt_logit_diff: float
    top1_rate: float
    # Accuracy split by whether the correct answer is the earlier or later of
    # the two candidate tokens in the prompt. See `answer_position_gap`.
    accuracy_answer_first: float = float("nan")
    accuracy_answer_second: float = float("nan")
    n_answer_first: int = 0
    n_answer_second: int = 0

    @property
    def separation(self) -> float:
        return self.mean_logit_diff - self.mean_corrupt_logit_diff

    @property
    def answer_position_gap(self) -> float:
        """How much accuracy depends on *where* the answer sits in the prompt.

        A model that ignores the task and always emits whichever candidate it
        saw first scores 1.0 on prompts where the answer happens to come first
        and 0.0 where it comes second. Overall accuracy then reports whatever
        the generator's position balance happens to be — 1.00 for an unbalanced
        prompt set, which looks like mastery and is a positional heuristic.

        We hit this exactly: a candidate binding task scored 0.98 with the
        answer in position one and 0.02 in position two. Anything above ~0.3
        here means accuracy is substantially explained by position, and the
        prompt set needs rebalancing before any circuit claim is made.
        """
        a, b = self.accuracy_answer_first, self.accuracy_answer_second
        if a != a or b != b:  # NaN — position not determinable for this task
            return float("nan")
        return abs(a - b)

    @property
    def position_confounded(self) -> bool:
        gap = self.answer_position_gap
        return gap == gap and gap > 0.3

    @property
    def usable(self) -> bool:
        """Whether circuit claims on this task/model are worth making.

        The bar is deliberately low — we want to *report* marginal tasks, not
        silently drop them — but three failure modes each make a faithfulness
        claim meaningless: the model is at chance, the corruption fails to
        remove the behaviour, or accuracy is really a positional shortcut.
        """
        return (
            self.accuracy >= 0.7
            and self.separation > 0.5
            and not self.position_confounded
        )

    def summary(self) -> str:
        flag = "usable" if self.usable else "NOT USABLE"
        line = (
            f"[{flag}] {self.task} on {self.model}, n={self.n_pairs}: "
            f"accuracy={self.accuracy:.2f} top1={self.top1_rate:.2f} "
            f"logit_diff={self.mean_logit_diff:+.2f} "
            f"corrupt={self.mean_corrupt_logit_diff:+.2f} "
            f"separation={self.separation:+.2f}"
        )
        gap = self.answer_position_gap
        if gap == gap:
            line += (
                f"\n         answer-first acc={self.accuracy_answer_first:.2f} "
                f"(n={self.n_answer_first}) · "
                f"answer-second acc={self.accuracy_answer_second:.2f} "
                f"(n={self.n_answer_second}) · gap={gap:.2f}"
            )
            if self.position_confounded:
                line += "  <-- POSITION-CONFOUNDED: accuracy tracks position, not the task"
        return line

    def as_dict(self) -> dict:
        first = self.accuracy_answer_first
        second = self.accuracy_answer_second
        gap = self.answer_position_gap
        return {
            "task": self.task,
            "model": self.model,
            "n_pairs": self.n_pairs,
            "accuracy": self.accuracy,
            "mean_logit_diff": self.mean_logit_diff,
            "mean_corrupt_logit_diff": self.mean_corrupt_logit_diff,
            "top1_rate": self.top1_rate,
            "separation": self.separation,
            "accuracy_answer_first": first if math.isfinite(first) else None,
            "accuracy_answer_second": second if math.isfinite(second) else None,
            "n_answer_first": self.n_answer_first,
            "n_answer_second": self.n_answer_second,
            "answer_position_gap": gap if math.isfinite(gap) else None,
            "position_confounded": self.position_confounded,
            "usable": self.usable,
        }


def screen_task(
    session, pairs: Sequence[PromptPair], task_name: str = "task", batch_size: int = 16
) -> TaskViability:
    """Measure whether the model actually performs a task before explaining it.

    Run this before any circuit work. It is two forward passes per batch and it
    is the difference between "this circuit explains 90% of the behaviour" and
    "this circuit explains 90% of nothing".
    """
    model = session.model
    correct_hits = 0
    top1_hits = 0
    clean_diffs: list[float] = []
    corrupt_diffs: list[float] = []
    # Split by whether the correct answer appears earlier or later than the
    # distractor in the prompt — the shortcut check.
    first_hits = first_n = second_hits = second_n = 0

    groups: dict[int, list[PromptPair]] = {}
    for p in pairs:
        groups.setdefault(model.to_tokens(p.clean).shape[1], []).append(p)

    for _, group in sorted(groups.items()):
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            clean = torch.cat([model.to_tokens(p.clean) for p in chunk], dim=0)
            corrupt = torch.cat([model.to_tokens(p.corrupt) for p in chunk], dim=0)
            c_ids = torch.tensor(
                [session.to_single_token(p.correct) for p in chunk], device=clean.device
            )
            w_ids = torch.tensor(
                [session.to_single_token(p.wrong) for p in chunk], device=clean.device
            )
            with torch.no_grad():
                clean_logits = model(clean)
                corrupt_logits = model(corrupt)

            idx = torch.arange(len(chunk), device=clean.device)
            cd = clean_logits[:, -1][idx, c_ids] - clean_logits[:, -1][idx, w_ids]
            xd = corrupt_logits[:, -1][idx, c_ids] - corrupt_logits[:, -1][idx, w_ids]
            clean_diffs += cd.tolist()
            corrupt_diffs += xd.tolist()
            correct_hits += int((cd > 0).sum())
            top1_hits += int((clean_logits[:, -1].argmax(-1) == c_ids).sum())

            for i, pair in enumerate(chunk):
                order = _answer_order(clean[i], int(c_ids[i]), int(w_ids[i]))
                hit = bool(cd[i] > 0)
                if order == "first":
                    first_n += 1
                    first_hits += hit
                elif order == "second":
                    second_n += 1
                    second_hits += hit

    n = max(len(clean_diffs), 1)
    return TaskViability(
        task=task_name,
        model=session.model_name,
        n_pairs=len(clean_diffs),
        accuracy=correct_hits / n,
        mean_logit_diff=sum(clean_diffs) / n,
        mean_corrupt_logit_diff=sum(corrupt_diffs) / n,
        top1_rate=top1_hits / n,
        accuracy_answer_first=first_hits / first_n if first_n else float("nan"),
        accuracy_answer_second=second_hits / second_n if second_n else float("nan"),
        n_answer_first=first_n,
        n_answer_second=second_n,
    )


def _answer_order(tokens: torch.Tensor, correct_id: int, wrong_id: int) -> str:
    """Does the correct answer token appear before or after the distractor?

    Returns ``"first"``, ``"second"``, or ``"n/a"`` when one of the candidates
    does not occur in the prompt at all — which is the normal case for tasks
    like greater-than and acronyms, where the answer is *computed* rather than
    copied from context. The position check only applies to copying tasks, and
    reporting NaN there is correct rather than a gap.
    """
    ids = tokens.tolist()
    try:
        c_at = ids.index(correct_id)
    except ValueError:
        return "n/a"
    try:
        w_at = ids.index(wrong_id)
    except ValueError:
        return "n/a"
    return "first" if c_at < w_at else "second"


# ---------------------------------------------------------------------------
# Shared generation helpers — every task needs these, and getting them wrong is
# how silently invalid prompt sets happen.
# ---------------------------------------------------------------------------


def single_token_words(session, pool: Sequence[str], *, prefix: str = " ") -> list[str]:
    """Filter a vocabulary to words this tokenizer keeps whole.

    Answers must be single tokens for the logit-difference metric to be
    well-defined, and vocabularies that are single tokens for GPT-2 are not
    necessarily single tokens for Pythia — so this is re-run per session rather
    than baked into the word lists.
    """
    keep: list[str] = []
    for w in pool:
        try:
            session.to_single_token(prefix + w)
            keep.append(w)
        except ValueError:
            continue
    return keep


def aligned(session, clean: str, corrupt: str) -> bool:
    """Whether a pair is safe for position-aligned patching."""
    return (
        session.model.to_tokens(clean).shape == session.model.to_tokens(corrupt).shape
    )
