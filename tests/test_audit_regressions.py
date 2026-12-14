"""Regression tests for defects found during the project-wide audit."""

import importlib
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from glassbox.analysis.ablation import ablate_heads
from scripts.analyse_grid import out_of_range, scope_effect


def test_simple_ablation_rejects_an_invalid_head_before_model_execution():
    """Bad browser input must be a ValueError/422, not a TransformerLens KeyError/500."""
    model = SimpleNamespace(cfg=SimpleNamespace(n_layers=3, n_heads=4))
    session = SimpleNamespace(model=model)

    with pytest.raises(ValueError, match=r"valid layers are 0\.\.2"):
        ablate_heads(session, "unused", [(9, 0)], mode="zero")


def test_api_turns_an_invalid_head_into_a_422(monkeypatch):
    api_module = importlib.import_module("glassbox.api.app")
    model = SimpleNamespace(cfg=SimpleNamespace(n_layers=3, n_heads=4))
    monkeypatch.setattr(api_module, "_session", SimpleNamespace(model=model))

    request = api_module.S.AblationRequest(
        prompt="unused", heads=[(9, 0)], mode="zero"
    )
    with pytest.raises(HTTPException) as exc:
        api_module.ablation(request)

    assert exc.value.status_code == 422
    assert "valid layers are 0..2" in exc.value.detail


def test_grid_diagnostic_uses_the_literal_closed_interval(capsys):
    cells = [
        {"sufficiency": -0.01, "corruption": "x"},
        {"sufficiency": 0.50, "corruption": "x"},
        {"sufficiency": 1.01, "corruption": "x"},
    ]

    out_of_range(cells)

    output = capsys.readouterr().out
    assert "1 below 0 (33.3%)" in output
    assert "1 above 1 (33.3%)" in output


def test_scope_effect_uses_the_even_sample_median(capsys):
    cells = []
    for i, swing in enumerate((0.2, 0.4, 0.8, 1.0)):
        base = {
            "task": "task",
            "circuit": "circuit",
            "template_set": f"set{i}",
            "corruption": "corr",
            "metric": "logit_diff",
            "ablation": "patch",
        }
        cells.extend(
            [
                {**base, "scope": "heads_only", "sufficiency": swing},
                {**base, "scope": "heads_and_mlps", "sufficiency": 0.0},
            ]
        )

    scope_effect(cells)

    assert "median swing 0.600" in capsys.readouterr().out
