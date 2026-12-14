"""The Glass Box API — every engine capability as an HTTP endpoint.

Design notes
------------
* **One Session, one lock.** The model is loaded once (8 GB budget) and every
  endpoint runs under a lock: TransformerLens hooks mutate global model state,
  so concurrent hooked runs would corrupt each other. Endpoints are plain
  ``def`` functions — FastAPI runs them in a threadpool, and the lock
  serialises actual model access.
* **Responses are the engine's dataclasses, flattened to JSON.** The engine is
  the source of truth for shapes; this layer only transports them.
* **Long operations stay bounded.** The search endpoint caps its budget so the
  UI never fires an hour-long request; the full research runs live in
  ``scripts/``, not behind HTTP.

Start it:
    uvicorn glassbox.api.app:app --port 8000
"""

from __future__ import annotations

import logging
import math
import threading
import uuid
from importlib import import_module

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from glassbox.api import schemas as S
from glassbox.session import Session

app = FastAPI(title="Glass Box", version="0.3.0")
logger = logging.getLogger(__name__)

MAX_PROMPT_TOKENS = 256
MAX_ATTENTION_TOKENS = 96
MAX_PATCHING_TOKENS = 64
MAX_RETAINED_AGENT_RUNS = 20

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_lock = threading.Lock()
_session: Session | None = None
_sae_bank = None


def get_session() -> Session:
    global _session
    if _session is None:
        try:
            _session = Session.load("gpt2-small")
        except Exception as error:
            logger.error("Could not load GPT-2 small (%s)", type(error).__name__)
            raise HTTPException(
                status_code=503,
                detail="Could not load GPT-2 small. Check that its weights are available to the server.",
            ) from error
    return _session


def get_bank():
    global _sae_bank
    if _sae_bank is None:
        from glassbox.analysis.sae import SAEBank

        _sae_bank = SAEBank(get_session())
    return _sae_bank


def _heads(pairs) -> list[tuple[int, int]]:
    return [(int(l), int(h)) for l, h in pairs]


def _prompt_token_count(s: Session, prompt: str, limit: int = MAX_PROMPT_TOKENS) -> int:
    count = s.model.to_tokens(prompt, move_to_device=False, truncate=False).shape[1]
    if count > limit:
        raise ValueError(
            f"Prompt has {count} tokens. This tool accepts up to {limit}, including the start token."
        )
    return count


def _validate_pair(s: Session, req: S.PairRequest, limit: int = MAX_PROMPT_TOKENS) -> None:
    clean_count = _prompt_token_count(s, req.clean, limit)
    corrupt_count = _prompt_token_count(s, req.corrupt, limit)
    if clean_count != corrupt_count:
        raise ValueError(
            f"Clean and corrupt prompts must have the same token count "
            f"(got {clean_count} and {corrupt_count})."
        )
    if s.to_single_token(req.correct) == s.to_single_token(req.wrong):
        raise ValueError("The correct and distractor answers must be different tokens.")


@app.get("/api/health")
def health() -> dict:
    s = _session
    if s is None:
        with _lock:
            s = get_session()
    return {"status": "ok", "model": s.model_name, "device": s.device, **s.summary()}


@app.post("/api/predict")
def predict(req: S.PromptRequest) -> dict:
    with _lock:
        s = get_session()
        try:
            _prompt_token_count(s, req.prompt)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        info = s.tokenize(req.prompt)
        logits = s.next_token_logits(req.prompt)
        probs = logits.softmax(-1)
        top = probs.topk(req.top_k)
        return {
            "tokens": info.str_tokens,
            "top": [
                {"token": s.str_token(int(i)), "prob": float(p)}
                for p, i in zip(top.values, top.indices)
            ],
        }


@app.post("/api/logit-lens")
def logit_lens_ep(req: S.LogitLensRequest) -> dict:
    from glassbox.analysis.logit_lens import logit_lens

    with _lock:
        try:
            s = get_session()
            _prompt_token_count(s, req.prompt)
            r = logit_lens(s, req.prompt, target=req.target, top_k=req.top_k)
        except ValueError as e:  # e.g. multi-token target
            raise HTTPException(status_code=422, detail=str(e))
        return {
            "prompt": r.prompt,
            "target": r.target,
            "layers": [
                {
                    "label": l.label,
                    "top_tokens": l.top_tokens,
                    "top_probs": l.top_probs,
                    "target_prob": l.target_prob,
                    "target_rank": l.target_rank,
                }
                for l in r.layers
            ],
        }


@app.post("/api/attention")
def attention(req: S.AttentionRequest) -> dict:
    from glassbox.model.attention import extract_attention, head_metrics

    with _lock:
        s = get_session()
        if req.layer is not None and req.layer >= s.cfg.n_layers:
            raise HTTPException(status_code=422, detail=f"layer must be < {s.cfg.n_layers}")
        try:
            _prompt_token_count(s, req.prompt, MAX_ATTENTION_TOKENS)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        r = extract_attention(s.model, req.prompt)
        if req.layer is not None:
            patterns = r.patterns[req.layer].unsqueeze(0)
        else:
            patterns = r.patterns
        return {
            "tokens": r.tokens,
            "n_layers": r.n_layers,
            "n_heads": r.n_heads,
            "layer": req.layer,
            "patterns": patterns.tolist(),
            "head_metrics": head_metrics(r),
        }


def _patching_response(r) -> dict:
    return {
        "kind": r.kind,
        "scores": r.scores.tolist(),
        "row_labels": r.row_labels,
        "col_labels": r.col_labels,
        "clean_logit_diff": r.clean_logit_diff,
        "corrupt_logit_diff": r.corrupt_logit_diff,
        "top": [
            {"row": row, "col": col, "score": score} for row, col, score in r.top(10)
        ],
    }


@app.post("/api/patching")
def patching(req: S.PatchingRequest) -> dict:
    from glassbox.analysis.eap import attribution_patching_heads
    from glassbox.analysis.patching import (
        activation_patching_heads,
        activation_patching_resid,
    )

    fn = {
        "head": activation_patching_heads,
        "resid": activation_patching_resid,
        "eap": attribution_patching_heads,
    }[req.kind]
    with _lock:
        try:
            s = get_session()
            _validate_pair(s, req, MAX_PATCHING_TOKENS)
            r = fn(s, req.clean, req.corrupt, req.correct, req.wrong)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        response = _patching_response(r)
        if req.kind == "eap" and s.device.startswith("mps"):
            response["warning"] = (
                "This gradient-based ranking used MPS and can vary between processes. "
                "Use CPU for reportable results."
            )
        return response


@app.post("/api/ablation")
def ablation(req: S.AblationRequest) -> dict:
    from glassbox.analysis.ablation import ablate_heads

    with _lock:
        try:
            r = ablate_heads(
                get_session(),
                req.prompt,
                _heads(req.heads),
                mode=req.mode,
                correct=req.correct,
                wrong=req.wrong,
                top_k=req.top_k,
                max_prompt_tokens=MAX_PROMPT_TOKENS,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        return {
            "components": r.components,
            "mode": r.mode,
            "baseline_top": [{"token": t, "prob": p} for t, p in r.baseline_top],
            "ablated_top": [{"token": t, "prob": p} for t, p in r.ablated_top],
            "logit_diff_before": r.logit_diff_before,
            "logit_diff_after": r.logit_diff_after,
        }


@app.post("/api/faithfulness")
def faithfulness(req: S.FaithfulnessRequest) -> dict:
    from glassbox.analysis.faithfulness import batch_circuit_faithfulness
    from glassbox.tasks import PromptPair, generate_pairs

    with _lock:
        s = get_session()
        try:
            if req.n_ioi_pairs > 1:
                pairs = generate_pairs(s, req.task, req.n_ioi_pairs, seed=0)
            else:
                _validate_pair(s, req)
                pairs = [
                    PromptPair(
                        clean=req.clean,
                        corrupt=req.corrupt,
                        correct=req.correct,
                        wrong=req.wrong,
                    )
                ]
            r = batch_circuit_faithfulness(
                s,
                pairs,
                _heads(req.circuit),
                metric=req.metric,
                ablation=req.ablation,
                include_mlps=req.include_mlps,
            )
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        if not all(math.isfinite(score) for score in (r.sufficiency, r.necessity)):
            raise HTTPException(
                status_code=422,
                detail=(
                    "The reference intervention produced no measurable score. "
                    "Try a different prompt pair, metric, or ablation."
                ),
            )
        return {
            "circuit": [list(c) for c in r.circuit],
            "labels": r.labels,
            "metric": r.metric,
            "ablation": r.ablation,
            "scope": "heads_and_mlps" if r.include_mlps else "heads_only",
            "n_pairs": r.n_pairs,
            "sufficiency": r.sufficiency,
            "necessity": r.necessity,
            "sufficiency_ci": list(r.sufficiency_ci) if r.n_pairs > 1 else [None, None],
            "necessity_ci": list(r.necessity_ci) if r.n_pairs > 1 else [None, None],
        }


@app.post("/api/search")
def search(req: S.SearchRequest) -> dict:
    from glassbox.analysis.search import greedy_circuit_search
    from glassbox.tasks import generate_ioi_pairs

    with _lock:
        s = get_session()
        pairs = generate_ioi_pairs(s, req.n_pairs, seed=0)
        try:
            r = greedy_circuit_search(
                s,
                pairs,
                metric=req.metric,
                ablation=req.ablation,
                pool_size=req.pool_size,
                max_size=req.max_size,
            )
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        response = r.as_dict()
        response["device"] = s.device
        response["reproducible"] = not s.device.startswith("mps")
        if not response["reproducible"]:
            response["warning"] = (
                "This interactive search used MPS, whose gradient rankings can vary "
                "between processes. Re-run reportable experiments on CPU."
            )
        return response


@app.post("/api/sae")
def sae(req: S.SAERequest) -> dict:
    from glassbox.analysis.sae import decompose

    with _lock:
        s = get_session()
        if s.model_name not in ("gpt2", "gpt2-small"):
            raise HTTPException(
                status_code=422, detail="Pretrained SAEs are wired up for gpt2-small only."
            )
        if req.layer >= s.cfg.n_layers:
            raise HTTPException(status_code=422, detail=f"layer must be < {s.cfg.n_layers}")
        try:
            token_count = _prompt_token_count(s, req.prompt)
            if not -token_count <= req.position < token_count:
                raise ValueError(f"position must be in the range {-token_count} to {token_count - 1}")
            r = decompose(
                s,
                req.prompt,
                req.layer,
                bank=get_bank(),
                top_k=req.top_k,
                position=req.position,
                fetch_labels=req.fetch_labels,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except Exception as error:
            logger.error("Sparse feature decomposition failed (%s)", type(error).__name__)
            raise HTTPException(
                status_code=503, detail="Sparse autoencoder unavailable. Check the local SAE setup."
            ) from error
        return {
            "prompt": r.prompt,
            "layer": r.layer,
            "position": r.position,
            "token": r.token,
            "features": [
                {
                    "index": f.index,
                    "activation": f.activation,
                    "label": f.label,
                    "neuronpedia_url": f.neuronpedia_url,
                }
                for f in r.features
            ],
        }


@app.post("/api/steer")
def steer_ep(req: S.SteeringRequest) -> dict:
    from glassbox.analysis.steering import steer

    with _lock:
        s = get_session()
        if req.layer >= s.cfg.n_layers:
            raise HTTPException(status_code=422, detail=f"layer must be < {s.cfg.n_layers}")
        try:
            _prompt_token_count(s, req.prompt)
            r = steer(
                s,
                req.prompt,
                req.layer,
                req.feature,
                strength=req.strength,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                bank=get_bank(),
            )
        except (IndexError, ValueError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        except Exception as error:
            logger.error("Feature steering failed (%s)", type(error).__name__)
            raise HTTPException(
                status_code=503, detail="Feature steering failed. Check the local SAE setup."
            ) from error
        return {
            "prompt": r.prompt,
            "layer": r.layer,
            "feature": r.feature,
            "strength": r.strength,
            "baseline_text": r.baseline_text,
            "steered_text": r.steered_text,
        }


@app.post("/api/attribution")
def attribution(req: S.AttributionRequest) -> dict:
    from glassbox.analysis.attribution import explain_token

    with _lock:
        try:
            s = get_session()
            _prompt_token_count(s, req.prompt)
            if req.concept_layer is not None and req.concept_layer >= s.cfg.n_layers:
                raise ValueError(f"concept layer must be < {s.cfg.n_layers}")
            r = explain_token(
                s,
                req.prompt,
                token=req.token,
                top_k=req.top_k,
                concept_layer=req.concept_layer,
                bank=get_bank() if req.concept_layer is not None else None,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        return {
            "prompt": r.prompt,
            "predicted_token": r.predicted_token,
            "predicted_prob": r.predicted_prob,
            "contributions": [
                {"label": c.label, "value": c.value} for c in r.contributions
            ],
            "concepts": r.concepts,
        }


# ---------------------------------------------------------------------------
# The agent — the one long-running operation, so it gets a different shape.
#
# A discovery episode takes minutes and dozens of model runs, which is far too
# long to hold an HTTP request open. Instead the run is started in a background
# thread and polled: the UI streams the agent's evidence log as it accumulates,
# which is the part worth watching — you see it form a hypothesis, measure it,
# and change its mind.
# ---------------------------------------------------------------------------

_agent_runs: dict[str, dict] = {}
_agent_lock = threading.Lock()


def _agent_json(value):
    """Represent unavailable measurements as standard JSON null values."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _agent_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_agent_json(item) for item in value]
    return value


@app.post("/api/agent/start")
def agent_start(req: S.AgentRunRequest) -> dict:
    try:
        from glassbox.agent.eval import evaluate_run
        from glassbox.agent.graph import run_discovery
        from glassbox.agent.llm import resolve_provider
        from glassbox.agent.state import AgentConfig
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="Optional agent dependencies are missing. Install Glass Box with the agent extra.",
        ) from error
    try:
        provider = resolve_provider(req.provider)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    try:
        import_module(provider.module)
    except ImportError as error:
        raise HTTPException(
            status_code=503, detail=f"Install the {provider.name} agent integration: {provider.pip}."
        ) from error

    run_id = uuid.uuid4().hex
    cfg = AgentConfig(
        provider=provider.name,
        model=req.agent_model or provider.default_model,
        task=req.task,
        max_steps=req.max_steps,
        max_forward_passes=req.max_forward_passes,
        n_train_pairs=req.n_train_pairs,
        blind=req.blind,
        seed=req.seed,
        verbose=False,
    )
    with _agent_lock:
        if any(run["status"] == "running" for run in _agent_runs.values()):
            raise HTTPException(status_code=409, detail="An investigation is already running.")
        if len(_agent_runs) >= MAX_RETAINED_AGENT_RUNS:
            del _agent_runs[next(iter(_agent_runs))]
        _agent_runs[run_id] = {"status": "running", "evidence": [], "config": vars(cfg)}

    def push(ev) -> None:
        """Stream each measurement to the poller as it happens."""
        with _agent_lock:
            entry = _agent_runs.get(run_id)
            if entry is not None:
                entry["evidence"].append(ev.as_dict())

    def worker() -> None:
        try:
            # The engine is not re-entrant (TransformerLens hooks are global
            # model state), so the agent holds the same lock every endpoint
            # does — other panels will block for the duration of a run. That is
            # the honest cost of one shared model on an 8 GB machine.
            with _lock:
                result = run_discovery(get_session(), cfg, on_evidence=push)
                comparison = evaluate_run(
                    get_session(), result, n_heldout=16, with_baselines=True
                )
            with _agent_lock:
                _agent_runs[run_id] = {
                    "status": "done",
                    "config": vars(cfg),
                    "run": result.as_dict(),
                    "comparison": comparison.as_dict(),
                    "evidence": [e.as_dict() for e in result.evidence],
                }
        except Exception as error:
            logger.error("Investigation %s failed (%s)", run_id, type(error).__name__)
            with _agent_lock:
                _agent_runs[run_id].update(
                    status="error",
                    error="Investigation failed. Check the server log and the provider configuration.",
                )

    try:
        threading.Thread(target=worker, daemon=True).start()
    except RuntimeError as error:
        with _agent_lock:
            del _agent_runs[run_id]
        raise HTTPException(status_code=503, detail="Could not start the investigation.") from error
    return {"run_id": run_id, "status": "running"}


@app.get("/api/agent/status/{run_id}")
def agent_status(run_id: str) -> dict:
    with _agent_lock:
        run = _agent_runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Unknown or expired run ID.")
        snapshot = {**run, "evidence": list(run["evidence"])}
    return _agent_json(snapshot)


@app.post("/api/ioi-pairs")
def ioi_pairs(req: S.IOIPairsRequest) -> dict:
    from glassbox.tasks import generate_ioi_pairs

    with _lock:
        pairs = generate_ioi_pairs(
            get_session(),
            req.n,
            template_set=req.template_set,
            corruption=req.corruption,
            seed=req.seed,
        )
        return {
            "pairs": [
                {
                    "clean": p.clean,
                    "corrupt": p.corrupt,
                    "correct": p.correct,
                    "wrong": p.wrong,
                }
                for p in pairs
            ]
        }
