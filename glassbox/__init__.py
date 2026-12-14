"""Glass Box — an interactive mechanistic interpretability framework.

The codebase has three layers:

* ``glassbox.model``    — load transformer LMs and reach their internals.
* ``glassbox.session``  — the shared :class:`~glassbox.session.Session` that owns
  one loaded model and serves it to every analysis operation.
* ``glassbox.analysis`` — the interpretability operations: logit lens, activation
  patching, ablation, faithfulness scoring, SAE feature decomposition, feature
  steering, attribution patching (fast circuit discovery), and token attribution.

The FastAPI backend and the React visualization layer are built on top of this
engine.
"""

from glassbox.session import Session

__version__ = "0.3.0"

__all__ = ["Session", "__version__"]
