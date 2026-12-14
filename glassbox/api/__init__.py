"""Layer 2 — the HTTP API.

A thin FastAPI wrapper around the engine: one endpoint per interpretability
operation, all sharing a single :class:`~glassbox.session.Session` (and its
activation cache) behind a lock. Start it with:

    uvicorn glassbox.api.app:app --reload
"""

from glassbox.api.app import app

__all__ = ["app"]
