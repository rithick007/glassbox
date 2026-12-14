"""How agent results are *reported* — where a benchmark quietly misleads.

Scoring code gets tested because it is obviously load-bearing. Reporting code
usually does not, and it is where a good result gets printed as a bad one (or
vice versa). Two cases here matter:

* A task with no published circuit has no agreement score. Printing F1 = 0.00
  reads as "the agent matched nothing" when the truth is "there is nothing to
  match against", and a reader skimming a results table cannot tell those apart.
* An agent that submitted nothing must not be scored as if it submitted an
  empty circuit that happened to be unfaithful.
"""

from __future__ import annotations

import math

import pytest

from glassbox.agent.eval import Comparison, CircuitScore
from glassbox.agent.state import AgentConfig, Evidence, RunResult


def score(name: str, f1: float = 0.5, size: int = 3) -> CircuitScore:
    return CircuitScore(
        name=name, circuit=[("head", 9, 9)] * size, size=size,
        sufficiency=0.8, necessity=0.4,
        sufficiency_ci=(0.7, 0.9), necessity_ci=(0.3, 0.5),
        precision=f1, recall=f1, f1=f1, forward_passes=400,
    )


class TestAgreementReporting:
    def test_documented_task_shows_agreement(self):
        c = Comparison(agent=score("agent"), task="ioi", has_reference=True)
        assert "F1=" in c.table()

    def test_undocumented_task_omits_agreement(self):
        """F1=0.00 against no reference would read as a failed run."""
        c = Comparison(agent=score("agent", f1=0.0), task="acronym", has_reference=False)
        table = c.table()
        assert "F1=" not in table
        assert "no published circuit" in table

    def test_faithfulness_is_always_shown(self):
        """The primary number survives whether or not a reference exists."""
        for has_ref in (True, False):
            c = Comparison(agent=score("agent"), has_reference=has_ref)
            assert "suff=" in c.table() and "nec=" in c.table()

    def test_table_lists_every_baseline(self):
        c = Comparison(
            agent=score("agent"),
            baselines=[score("topk_eap"), score("greedy"), score("random")],
        )
        table = c.table()
        for name in ("agent", "topk_eap", "greedy", "random"):
            assert name in table

    def test_as_dict_records_whether_agreement_was_available(self):
        """Downstream analysis must be able to tell a 0 from a not-applicable."""
        c = Comparison(agent=score("agent", f1=0.0), task="acronym", has_reference=False)
        d = c.as_dict()
        assert d["has_reference"] is False
        assert d["task"] == "acronym"


class TestEmptySubmission:
    def test_a_run_that_submitted_nothing_scores_nan_not_zero(self):
        """Budget-exhausted with no answer is not the same as a bad answer.

        Zero would average into a mean sufficiency and drag it down as though
        the agent had produced a wrong circuit; NaN is dropped instead.
        """
        s = CircuitScore(
            name="agent", circuit=[], size=0,
            sufficiency=float("nan"), necessity=float("nan"),
            sufficiency_ci=(float("nan"), float("nan")),
            necessity_ci=(float("nan"), float("nan")),
            precision=0.0, recall=0.0, f1=0.0,
        )
        assert math.isnan(s.sufficiency)
        assert s.size == 0

    def test_result_serialises_an_empty_circuit(self):
        r = RunResult(
            config=AgentConfig(task="acronym"), circuit=[], hypothesis="",
            rationale="", stop_reason="budget_exhausted", steps=12,
            forward_passes=1500, evidence=[Evidence(1, "model_info", {}, "", 1)],
        )
        d = r.as_dict()
        assert d["circuit"] == []
        assert d["stop_reason"] == "budget_exhausted"
        assert d["task"] == "acronym"


class TestRunResultSerialisation:
    def test_evidence_log_round_trips(self):
        """The evidence log is the audit trail for every claim — it must persist."""
        evidence = [
            Evidence(1, "attribution_ranking", {"n_pairs": 4}, "top L9H9", 48),
            Evidence(2, "score_circuit", {"heads": [("head", 9, 9)]}, "suff=0.4", 5),
        ]
        r = RunResult(
            config=AgentConfig(), circuit=[("head", 9, 9)], hypothesis="h",
            rationale="because", stop_reason="submitted", steps=2,
            forward_passes=53, evidence=evidence,
        )
        d = r.as_dict()
        assert len(d["evidence"]) == 2
        assert d["evidence"][1]["tool"] == "score_circuit"
        assert d["forward_passes"] == 53

    def test_blind_condition_is_recorded(self):
        """The control condition must be identifiable in the output file."""
        r = RunResult(
            config=AgentConfig(blind=True), circuit=[("head", 9, 9)],
            hypothesis="", rationale="", stop_reason="submitted",
            steps=1, forward_passes=3,
        )
        assert r.as_dict()["blind"] is True


class TestGapReporting:
    """The grounded-vs-blind gap must not be printed when it is not a gap.

    A run that hits the step cap without submitting scores nan. Averaging that
    in yields "measurement is worth +nan sufficiency" -- a line shaped exactly
    like a finding, carrying none. This is the failure mode the whole project
    argues against, so it is worth a test rather than a comment.
    """

    def _report(self, records, capsys):
        from scripts.exp_agent_discovery import report
        report(records)
        return capsys.readouterr().out

    def _rec(self, condition, suff, task="ioi"):
        return {
            "task": task, "condition": condition, "seed": 0,
            "comparison": {
                "has_reference": True,
                "agent": {"sufficiency": suff, "necessity": 0.9, "f1": 0.5,
                          "grounding_rate": 0.0, "forward_passes": 10,
                          "size": 3},
                "baselines": [],
            },
        }

    def test_nan_arm_is_not_averaged_into_the_gap(self, capsys):
        out = self._report(
            [self._rec("grounded", float("nan")), self._rec("blind", 0.05)],
            capsys,
        )
        # `suff=+nan` on the per-condition row is correct and wanted: it says
        # honestly that the grounded run scored nothing. What must never appear
        # is a nan in the *gap* line, which is the line shaped like a finding.
        gap_lines = [ln for ln in out.splitlines() if "->" in ln]
        assert gap_lines, out
        assert not any("nan" in ln for ln in gap_lines)
        assert "no gap reportable" in out

    def test_gap_is_reported_when_both_arms_submitted(self, capsys):
        out = self._report(
            [self._rec("grounded", 0.80), self._rec("blind", 0.05)], capsys
        )
        assert "+0.750" in out

    def test_partial_arms_disclose_how_many_were_dropped(self, capsys):
        out = self._report(
            [self._rec("grounded", 0.80), self._rec("grounded", float("nan")),
             self._rec("blind", 0.05)],
            capsys,
        )
        assert "1/2 grounded" in out
        assert "never submitted" in out
