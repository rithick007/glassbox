"""Request schemas for the Glass Box API.

Responses are plain dicts assembled from the engine's dataclasses — the
engine already defines the shapes, and mirroring every dataclass as a second
Pydantic model would just be duplication. Requests, however, are validated
strictly: they come from the browser.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PromptRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)


class LogitLensRequest(PromptRequest):
    target: str | None = None


class AttentionRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    layer: int | None = Field(default=None, ge=0)  # None = all layers


class PairRequest(BaseModel):
    """A clean/corrupt pair with single-token answers — the causal setup."""

    clean: str = Field(min_length=1, max_length=2000)
    corrupt: str = Field(min_length=1, max_length=2000)
    correct: str
    wrong: str


class PatchingRequest(PairRequest):
    kind: str = Field(default="head", pattern="^(head|resid|eap)$")


class AblationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    heads: list[tuple[int, int]] = Field(min_length=1, max_length=50)
    mode: str = Field(default="mean", pattern="^(mean|zero)$")
    correct: str | None = None
    wrong: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class FaithfulnessRequest(PairRequest):
    circuit: list[tuple[int, int]] = Field(min_length=1, max_length=150)
    metric: str = Field(default="logit_diff", pattern="^(logit_diff|prob_diff|kl)$")
    ablation: str = Field(default="patch", pattern="^(patch|zero|mean|resample)$")
    # >1 scores the circuit over a *generated* task distribution instead of the
    # single pair — this is where the CIs come from.
    n_ioi_pairs: int = Field(default=1, ge=1, le=64)
    task: str = Field(default="ioi", pattern="^(ioi|greater_than|acronym)$")
    # Which components count as "everything else" when the complement is
    # ablated. This is not a detail: on IOI the canonical name-mover circuit
    # scores ~0.99 sufficiency with MLPs excluded and ~0.01 with them included.
    # Exposed in the UI because a sufficiency score without its scope is
    # uninterpretable.
    include_mlps: bool = True


class SearchRequest(BaseModel):
    metric: str = Field(default="logit_diff", pattern="^(logit_diff|prob_diff|kl)$")
    ablation: str = Field(default="patch", pattern="^(patch|zero|mean|resample)$")
    n_pairs: int = Field(default=8, ge=4, le=32)
    pool_size: int = Field(default=12, ge=4, le=48)
    max_size: int = Field(default=6, ge=1, le=20)


class SAERequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    layer: int = Field(ge=0)
    position: int = Field(default=-1)
    top_k: int = Field(default=10, ge=1, le=50)
    fetch_labels: bool = True


class SteeringRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    layer: int = Field(ge=0)
    feature: int = Field(ge=0)
    strength: float = Field(default=8.0, ge=-100, le=100)
    max_new_tokens: int = Field(default=30, ge=1, le=100)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)


class AttributionRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    token: str | None = None
    top_k: int = Field(default=8, ge=1, le=30)
    concept_layer: int | None = Field(default=None, ge=0)


class IOIPairsRequest(BaseModel):
    n: int = Field(default=8, ge=1, le=64)
    template_set: str = Field(default="canonical", pattern="^(canonical|paraphrase)$")
    corruption: str = Field(default="swap", pattern="^(swap|abc)$")
    seed: int = 0


class AgentRunRequest(BaseModel):
    """Kick off an autonomous discovery episode.

    Budgets are capped well below the research runners': the UI's job is to
    show the *method* — hypothesise, measure, revise — not to reproduce a
    paper number. The full-scale runs live in ``scripts/``.
    """

    task: str = Field(default="ioi", pattern="^(ioi|greater_than|acronym)$")
    # Default to whichever API key the server has; the UI should work with a
    # free-tier key and not demand one specific vendor's billing.
    provider: str = Field(
        default="auto", pattern="^(auto|anthropic|google|groq|openrouter)$"
    )
    agent_model: str | None = None
    max_steps: int = Field(default=14, ge=2, le=30)
    max_forward_passes: int = Field(default=1500, ge=200, le=6000)
    n_train_pairs: int = Field(default=8, ge=4, le=32)
    # The control condition, exposed in the UI on purpose: watching the same
    # agent answer with and without measurement tools is the demo.
    blind: bool = False
    seed: int = Field(default=0, ge=0, le=999)
