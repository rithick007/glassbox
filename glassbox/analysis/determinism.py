"""Reproducibility guard for gradient-based analysis.

The bug this exists to catch
----------------------------
On Apple-Silicon MPS with PyTorch 2.7, backward passes through this model are
**not reproducible across processes**. Run the same attribution ranking, same
seed, same prompts, in three separate Python processes and you get three
different orderings:

    L9H9,  L0MLP, L9H6,  L10H0, ...
    L0MLP, L4MLP, L7H9,  L6H9,  ...
    L8MLP, L11H10, L7H3, L10MLP, ...

Within a single process it is deterministic, which is exactly what makes this
dangerous: every check you would naturally run — rerun the cell, rerun the
function, compare two circuits — passes. It only shows up when a result is
reproduced in a fresh process, which is to say when someone else tries to
reproduce it.

Forward-only computation is unaffected. Faithfulness scores and exact patching
are bit-identical across processes and between MPS and CPU, so the ablation and
patching results in this project stand. What is affected is anything that takes
a gradient: attribution patching, EAP-IG, edge attribution, and — critically —
anything *seeded* by them, which includes the greedy circuit search.

We found this because a logged attribution ranking failed to reproduce, having
first mis-attributed the discrepancy to sample size and then to a stale seed.
Neither was true. The guard below makes the failure loud instead.
"""

from __future__ import annotations

import os
import warnings

# Warn once per process rather than once per call: an experiment loop would
# otherwise emit thousands of identical warnings and train the reader to ignore
# them.
_warned = False

ENV_OPT_OUT = "GLASSBOX_ALLOW_NONDETERMINISTIC_GRAD"


class NondeterministicBackendError(RuntimeError):
    pass


def check_gradient_determinism(session, *, strict: bool | None = None) -> None:
    """Guard a gradient-based operation against a non-reproducible backend.

    Args:
        session: The :class:`~glassbox.session.Session` about to be used.
        strict: Raise instead of warning. Defaults to False, so interactive use
            and the demo scripts keep working; experiment runners that produce
            reported numbers should pass ``strict=True``.

    Raises:
        NondeterministicBackendError: if ``strict`` and the backend is MPS.
    """
    global _warned
    device = str(getattr(session, "device", "")).lower()
    if "mps" not in device:
        return
    if os.environ.get(ENV_OPT_OUT):
        return

    message = (
        "Gradient-based attribution on the MPS backend is not reproducible "
        "across processes: identical inputs give different rankings in a fresh "
        "Python process, while appearing perfectly stable within one. "
        "Forward-only results (faithfulness, exact patching) are unaffected.\n"
        "  Fix: load the model on CPU for any gradient-based result you intend "
        "to report — Session.load(name, device='cpu').\n"
        f"  To silence this deliberately, set {ENV_OPT_OUT}=1."
    )
    if strict:
        raise NondeterministicBackendError(message)
    if not _warned:
        _warned = True
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def reproducible_device(preferred: str | None = None) -> str:
    """The device to use for a result that must reproduce elsewhere.

    Returns ``preferred`` when given, otherwise ``"cpu"``. Experiment runners
    call this rather than defaulting to the fastest available backend, because
    a number nobody else can reproduce is not worth the speed-up.
    """
    return preferred or "cpu"
