"""Unit tests for the faithfulness scorer's arithmetic — no model required.

`faithfulness.py` is the measurement instrument the whole research track rests
on. If its normalisation is wrong, every number in the paper is wrong, and a
sanity check on the shape of the definitions is the cheapest possible guard.
"""

from __future__ import annotations

import math

import pytest
import torch

from glassbox.analysis.faithfulness import (
    FaithfulnessResult,
    _bootstrap_ci,
    _final_metrics,
)


class TestSufficiencyNecessity:
    """Both scores are normalised so 'behaviour destroyed' == 0, 'intact' == 1."""

    def test_perfect_circuit_scores_one_on_both(self):
        r = FaithfulnessResult(
            circuit=[(9, 9)], m_full=4.0, m_corrupt=-2.0,
            m_circuit_only=4.0,      # circuit alone reproduces the behaviour
            m_minus_circuit=-2.0,    # removing it destroys the behaviour
        )
        assert r.sufficiency == pytest.approx(1.0)
        assert r.necessity == pytest.approx(1.0)

    def test_irrelevant_circuit_scores_zero_on_both(self):
        r = FaithfulnessResult(
            circuit=[(0, 0)], m_full=4.0, m_corrupt=-2.0,
            m_circuit_only=-2.0,     # alone it does nothing
            m_minus_circuit=4.0,     # removing it changes nothing
        )
        assert r.sufficiency == pytest.approx(0.0)
        assert r.necessity == pytest.approx(0.0)

    def test_scores_are_independent_of_metric_scale(self):
        """Doubling the logit-diff scale must not move a normalised score."""
        a = FaithfulnessResult([(9, 9)], 4.0, -2.0, 1.0, 0.0)
        b = FaithfulnessResult([(9, 9)], 8.0, -4.0, 2.0, 0.0)
        assert a.sufficiency == pytest.approx(b.sufficiency)
        assert a.necessity == pytest.approx(b.necessity)

    def test_degenerate_denominator_is_nan_not_a_crash(self):
        """If clean and corrupt behave identically there is nothing to explain."""
        r = FaithfulnessResult([(9, 9)], 1.0, 1.0, 1.0, 1.0)
        assert math.isnan(r.sufficiency)
        assert math.isnan(r.necessity)


class TestMetrics:
    def _logits(self, correct_logit: float, wrong_logit: float) -> torch.Tensor:
        logits = torch.zeros(1, 2, 5)
        logits[0, -1, 0] = correct_logit
        logits[0, -1, 1] = wrong_logit
        return logits

    def test_logit_diff(self):
        out = _final_metrics(
            self._logits(3.0, 1.0), torch.tensor([0]), torch.tensor([1]),
            "logit_diff", None,
        )
        assert out.item() == pytest.approx(2.0)

    def test_prob_diff_is_bounded(self):
        out = _final_metrics(
            self._logits(10.0, -10.0), torch.tensor([0]), torch.tensor([1]),
            "prob_diff", None,
        )
        assert 0.0 < out.item() <= 1.0

    def test_kl_of_a_distribution_with_itself_is_zero(self):
        logits = self._logits(3.0, 1.0)
        full_logprobs = logits[:, -1].log_softmax(-1)
        out = _final_metrics(
            logits, torch.tensor([0]), torch.tensor([1]), "kl", full_logprobs
        )
        assert out.item() == pytest.approx(0.0, abs=1e-6)

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="metric must be"):
            _final_metrics(
                self._logits(1.0, 0.0), torch.tensor([0]), torch.tensor([1]),
                "nonsense", None,
            )


class TestBootstrapCI:
    def test_interval_brackets_the_mean(self):
        values = [0.4, 0.5, 0.6, 0.55, 0.45, 0.5, 0.52, 0.48]
        lo, hi = _bootstrap_ci(values, n_boot=500, seed=0)
        assert lo <= sum(values) / len(values) <= hi

    def test_is_deterministic_given_a_seed(self):
        values = [0.1, 0.9, 0.5, 0.3]
        assert _bootstrap_ci(values, n_boot=200, seed=7) == _bootstrap_ci(
            values, n_boot=200, seed=7
        )

    def test_zero_variance_gives_a_point_interval(self):
        lo, hi = _bootstrap_ci([0.5] * 8, n_boot=200, seed=0)
        assert lo == pytest.approx(0.5)
        assert hi == pytest.approx(0.5)

    def test_too_few_samples_is_nan_not_a_crash(self):
        lo, hi = _bootstrap_ci([0.5])
        assert math.isnan(lo) and math.isnan(hi)
