"""Unit tests for the agent's scoring logic — no model download required.

These cover the parts of the benchmark that must be right for the numbers in
the paper to mean anything: set agreement, the grounding-rate definition, and
head parsing from LLM-emitted JSON.
"""

from __future__ import annotations

import pytest

from glassbox.agent.eval import IOI_NAME_MOVERS, agreement, grounding_rate
from glassbox.agent.state import AgentConfig, Evidence, RunResult
from glassbox.agent.tools import _parse_heads


def _run(circuit, evidence) -> RunResult:
    return RunResult(
        config=AgentConfig(),
        circuit=circuit,
        hypothesis="",
        rationale="",
        stop_reason="submitted",
        steps=1,
        forward_passes=0,
        evidence=evidence,
    )


def _ev(tool: str, **args) -> Evidence:
    return Evidence(step=1, tool=tool, args=args, summary="", forward_passes=0)


class TestAgreement:
    def test_exact_match_scores_one(self):
        p, r, f1 = agreement(IOI_NAME_MOVERS, IOI_NAME_MOVERS)
        assert (p, r, f1) == (1.0, 1.0, 1.0)

    def test_disjoint_scores_zero(self):
        p, r, f1 = agreement([(0, 0), (1, 1)], IOI_NAME_MOVERS)
        assert (p, r, f1) == (0.0, 0.0, 0.0)

    def test_precision_penalises_padding(self):
        """A circuit padded with junk keeps recall but loses precision."""
        padded = IOI_NAME_MOVERS + [(0, 0), (1, 1), (2, 3)]
        p, r, _ = agreement(padded, IOI_NAME_MOVERS)
        assert r == 1.0
        assert p == pytest.approx(0.5)

    def test_recall_penalises_undershooting(self):
        p, r, _ = agreement([(9, 9)], IOI_NAME_MOVERS)
        assert p == 1.0
        assert r == pytest.approx(1 / 3)

    def test_order_and_duplicates_do_not_matter(self):
        assert agreement([(9, 9), (9, 6), (9, 9)], [(9, 6), (9, 9)])[2] == 1.0

    def test_empty_circuit_is_zero_not_error(self):
        assert agreement([], IOI_NAME_MOVERS) == (0.0, 0.0, 0.0)


class TestGroundingRate:
    def test_fully_measured_circuit_is_one(self):
        result = _run(
            [("head", 9, 9), ("head", 10, 0)],
            [_ev("score_circuit", heads=[("head", 9, 9), ("head", 10, 0)])],
        )
        assert grounding_rate(result) == 1.0

    def test_unmeasured_head_lowers_the_rate(self):
        """The head asserted but never tested is the hallucination we count."""
        result = _run(
            [("head", 9, 9), ("head", 10, 0), ("mlp", 11, -1)],
            [_ev("score_circuit", heads=[("head", 9, 9), ("head", 10, 0)])],
        )
        assert grounding_rate(result) == pytest.approx(2 / 3)

    def test_attribution_ranking_alone_does_not_ground(self):
        """Attribution patching is a first-order approximation — triage, not proof."""
        result = _run([("head", 9, 9)], [_ev("attribution_ranking", n_pairs=4)])
        assert grounding_rate(result) == 0.0

    def test_exact_sweep_grounds_every_head(self):
        """An exact sweep does intervene on each head individually."""
        result = _run([("head", 9, 9), ("head", 5, 5)], [_ev("exact_head_patching", pair_index=0)])
        assert grounding_rate(result) == 1.0

    def test_blind_run_grounds_nothing(self):
        result = _run([("head", 9, 9), ("head", 9, 6)], [_ev("token_attribution", pair_index=0)])
        assert grounding_rate(result) == 0.0

    def test_no_circuit_is_nan(self):
        assert grounding_rate(_run([], [])) != grounding_rate(_run([], []))  # NaN


class TestComponentParsing:
    def test_parses_json_style_lists(self):
        """LangChain hands us [[9, 9], ...] — the shape an LLM actually emits."""
        assert _parse_heads([[9, 9], [10, 0]]) == [("head", 9, 9), ("head", 10, 0)]

    def test_coerces_numeric_strings_via_int(self):
        assert _parse_heads([["9", "9"]]) == [("head", 9, 9)]

    def test_agent_can_propose_an_mlp(self):
        """A circuit language without MLPs guarantees head-only circuits."""
        assert _parse_heads([[9, 9], ["mlp", 8]]) == [("head", 9, 9), ("mlp", 8, -1)]

    def test_rejects_malformed_entries(self):
        with pytest.raises(ValueError, match="unknown component kind"):
            _parse_heads([("neuron", 9, 9)])
