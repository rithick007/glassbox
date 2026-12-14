"""Task datasets — the behaviours whose circuits we explain.

A "task" in circuit work is a *distribution* of minimally-different prompt
pairs, not a single example. Everything downstream (faithfulness with
confidence intervals, circuit search, the stress-test grid, the agent) consumes
lists of :class:`~glassbox.tasks.base.PromptPair`.

Three tasks, chosen because they answer different questions:

* ``ioi`` — name copying driven by attention to a repeated token. The field's
  reference behaviour; lets us validate the engine against Wang et al. (2022).
* ``greater_than`` — numeric comparison. A genuinely different computation, and
  also documented (Hanna et al. 2023), so it tests whether verdict instability
  is a property of the *methodology* rather than of IOI.
* ``binding`` — binding an attribute to the entity it modifies. **No published
  circuit exists.** That is the point: a result on this task cannot be
  recitation of a paper the model memorised, which is what makes it the control
  for the agentic experiments.

Always call :func:`~glassbox.tasks.base.screen_task` before scoring circuits on
a task: a faithfulness number on a behaviour the model does not exhibit is
meaningless, and the screen costs two forward passes per batch.
"""

from glassbox.tasks.base import (
    PromptPair,
    Task,
    TaskViability,
    screen_task,
    single_token_words,
)
from glassbox.tasks.acronym import TASK as ACRONYM_TASK
from glassbox.tasks.acronym import generate_acronym_pairs
from glassbox.tasks.greater_than import TASK as GREATER_THAN_TASK
from glassbox.tasks.greater_than import generate_greater_than_pairs
from glassbox.tasks.ioi import TASK as IOI_TASK
from glassbox.tasks.ioi import generate_ioi_pairs

TASKS: dict[str, Task] = {
    IOI_TASK.name: IOI_TASK,
    GREATER_THAN_TASK.name: GREATER_THAN_TASK,
    ACRONYM_TASK.name: ACRONYM_TASK,
}


def get_task(name: str) -> Task:
    """Look up a task by name, with a message that lists the alternatives."""
    try:
        return TASKS[name]
    except KeyError:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}") from None


def generate_pairs(session, task: str, n: int = 32, **kwargs) -> list[PromptPair]:
    """Generate pairs for any registered task — the task-agnostic entry point."""
    return get_task(task).generate(session, n, **kwargs)


__all__ = [
    "PromptPair",
    "Task",
    "TaskViability",
    "TASKS",
    "get_task",
    "generate_pairs",
    "screen_task",
    "single_token_words",
    "generate_ioi_pairs",
    "generate_greater_than_pairs",
    "generate_acronym_pairs",
    "IOI_TASK",
    "GREATER_THAN_TASK",
    "ACRONYM_TASK",
]
