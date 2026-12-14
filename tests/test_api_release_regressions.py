"""Checks for user-visible failure modes in the local API."""

import importlib
from types import SimpleNamespace

import torch
from fastapi.testclient import TestClient


def _api():
    return importlib.import_module("glassbox.api.app")


def _session(lengths, **model_options):
    model = SimpleNamespace(
        to_tokens=lambda prompt, **options: torch.zeros((1, lengths[prompt])),
        cfg=SimpleNamespace(n_layers=2),
        **model_options,
    )
    return SimpleNamespace(model=model, cfg=model.cfg, to_single_token={" A": 0, " B": 1}.__getitem__)


def _pair(clean="one two", corrupt="one three", **options):
    return {"clean": clean, "corrupt": corrupt, "correct": " A", "wrong": " B", **options}


def test_attention_rejects_oversized_input_before_inference(monkeypatch):
    api = _api()
    monkeypatch.setattr(api, "_session", _session({"long prompt": 97}))

    response = TestClient(api.app).post("/api/attention", json={"prompt": "long prompt"})

    assert response.status_code == 422
    assert "up to 96" in response.json()["detail"]


def test_patching_rejects_pair_without_a_logit_gap(monkeypatch):
    api = _api()
    session = _session(
        {"one two": 3, "one three": 3},
        run_with_cache=lambda tokens: (torch.zeros((1, 3, 2)), {}),
    )
    monkeypatch.setattr(api, "_session", session)

    response = TestClient(api.app).post("/api/patching", json=_pair())

    assert response.status_code == 422
    assert "logit gap" in response.json()["detail"]


def test_faithfulness_rejects_unaligned_prompts(monkeypatch):
    api = _api()
    monkeypatch.setattr(api, "_session", _session({"one two": 3, "one": 2}))

    response = TestClient(api.app).post(
        "/api/faithfulness", json=_pair(corrupt="one", circuit=[[0, 0]])
    )

    assert response.status_code == 422
    assert "same token count" in response.json()["detail"]


def test_faithfulness_serializes_single_pair_intervals(monkeypatch):
    api = _api()
    analysis = importlib.import_module("glassbox.analysis.faithfulness")
    monkeypatch.setattr(api, "_session", _session({"one two": 3, "one three": 3}))
    score = SimpleNamespace(
        circuit=[("head", 0, 0)],
        labels=["L0H0"],
        metric="logit_diff",
        ablation="patch",
        include_mlps=True,
        n_pairs=1,
        sufficiency=0.6,
        necessity=0.4,
        sufficiency_ci=(float("nan"), float("nan")),
        necessity_ci=(float("nan"), float("nan")),
    )
    monkeypatch.setattr(analysis, "batch_circuit_faithfulness", lambda *args, **kwargs: score)
    client = TestClient(api.app)

    response = client.post("/api/faithfulness", json=_pair(circuit=[[0, 0]]))

    assert response.status_code == 200
    assert response.json()["sufficiency_ci"] == [None, None]
    score.sufficiency = float("nan")
    assert client.post("/api/faithfulness", json=_pair(circuit=[[0, 0]])).status_code == 422


def test_agent_limits_active_runs(monkeypatch):
    api = _api()
    llm = importlib.import_module("glassbox.agent.llm")
    monkeypatch.setattr(api, "_agent_runs", {"active": {"status": "running", "evidence": []}})
    monkeypatch.setattr(llm, "resolve_provider", lambda name: SimpleNamespace(
        name="google", module="math", default_model="example",
    ))

    response = TestClient(api.app).post("/api/agent/start", json={})

    assert response.status_code == 409
    assert list(api._agent_runs) == ["active"]


def test_agent_status_serializes_unavailable_measurements(monkeypatch):
    api = _api()
    monkeypatch.setattr(api, "_agent_runs", {
        "done": {
            "status": "done",
            "evidence": [],
            "comparison": {"agent": {"sufficiency_ci": (float("nan"), float("nan"))}},
        },
    })

    response = TestClient(api.app).get("/api/agent/status/done")

    assert response.status_code == 200
    assert response.json()["comparison"]["agent"]["sufficiency_ci"] == [None, None]
