"""Unit tests for the statistics that carry the paper's quantitative claims.

The variance decomposition is the difference between "verdicts are unstable"
and "ablation scope explains X% of the variance". If it is wrong, the headline
is wrong, and it is exactly the kind of code whose output looks reasonable
regardless of correctness — so it gets constructed cases with known answers.
"""

from __future__ import annotations

import math

import pytest

from glassbox.analysis.stats import (
    bootstrap_ci,
    cohens_d,
    conditional_effect,
    holm_bonferroni,
    paired_bootstrap,
    variance_decomposition,
)


class TestPairedBootstrap:
    def test_detects_a_constant_shift(self):
        a = [0.5, 0.6, 0.4, 0.55, 0.45, 0.5]
        b = [x - 0.2 for x in a]
        r = paired_bootstrap(a, b, n_boot=2000, seed=0)
        assert r.mean_difference == pytest.approx(0.2)
        assert r.significant
        assert r.p_value < 0.05

    def test_pairing_beats_comparing_two_noisy_means(self):
        """The point of pairing: a small consistent shift under large spread."""
        a = [0.10, 0.90, 0.50, 0.20, 0.80, 0.40, 0.60, 0.30]
        b = [x - 0.05 for x in a]  # tiny shift, huge between-prompt variance
        paired = paired_bootstrap(a, b, n_boot=2000, seed=0)
        assert paired.significant, "pairing should resolve a consistent small shift"
        # Unpaired CIs on the raw values overlap almost entirely.
        lo_a, hi_a = bootstrap_ci(a, n_boot=2000, seed=0)
        lo_b, hi_b = bootstrap_ci(b, n_boot=2000, seed=0)
        assert lo_a < hi_b and lo_b < hi_a

    def test_no_difference_is_not_significant(self):
        a = [0.5, 0.6, 0.4, 0.55]
        r = paired_bootstrap(a, list(a), n_boot=1000, seed=0)
        assert r.mean_difference == pytest.approx(0.0)
        assert not r.significant

    def test_mismatched_lengths_are_an_error_not_a_truncation(self):
        """Different lengths mean different prompts were dropped — not pairable."""
        with pytest.raises(ValueError, match="same prompts"):
            paired_bootstrap([0.1, 0.2, 0.3], [0.1, 0.2])

    def test_single_observation_is_nan_not_a_crash(self):
        r = paired_bootstrap([0.5], [0.3])
        assert math.isnan(r.p_value)


class TestHolmBonferroni:
    def test_rejects_clearly_significant_results(self):
        assert holm_bonferroni([0.001, 0.002, 0.9]) == [True, True, False]

    def test_step_down_stops_at_the_first_failure(self):
        """Once a p-value fails its threshold, nothing larger is tested."""
        # m=3: 0.001 <= .05/3, then 0.001 <= .05/2, then 0.9 > .05 -> stop.
        assert holm_bonferroni([0.001, 0.9, 0.001]) == [True, False, True]
        # m=3: 0.02 > .05/3 = .0167 -> nothing is rejected at all.
        assert holm_bonferroni([0.02, 0.03, 0.04]) == [False, False, False]

    def test_is_more_powerful_than_bonferroni(self):
        """Holm rejects a p-value plain Bonferroni would keep, same FWER."""
        p = [0.01, 0.04]
        bonferroni = [x <= 0.05 / len(p) for x in p]  # [True, False]
        assert bonferroni == [True, False]
        assert holm_bonferroni(p) == [True, True]

    def test_preserves_input_order(self):
        assert holm_bonferroni([0.9, 0.0001]) == [False, True]

    def test_empty_input(self):
        assert holm_bonferroni([]) == []


class TestVarianceDecomposition:
    def test_a_single_dominant_factor_is_identified(self):
        """Response depends only on `scope`; everything else is noise-free."""
        cells = [
            {"scope": s, "metric": m, "sufficiency": 1.0 if s == "heads_only" else 0.0}
            for s in ("heads_only", "heads_and_mlps")
            for m in ("logit_diff", "kl")
        ]
        d = variance_decomposition(cells, ["scope", "metric"], interactions=False)
        assert d.explained["scope"] == pytest.approx(1.0)
        assert d.explained["metric"] == pytest.approx(0.0)

    def test_swing_reports_the_group_means(self):
        cells = [
            {"scope": "heads_only", "sufficiency": 0.9},
            {"scope": "heads_only", "sufficiency": 0.9},
            {"scope": "heads_and_mlps", "sufficiency": 0.1},
            {"scope": "heads_and_mlps", "sufficiency": 0.1},
        ]
        d = variance_decomposition(cells, ["scope"], interactions=False)
        lo, hi = d.swing["scope"]
        assert (lo, hi) == pytest.approx((0.1, 0.9))

    def test_pure_interaction_is_invisible_to_main_effects(self):
        """The exact failure mode that made scope look irrelevant on the real grid."""
        # XOR: neither factor alone predicts anything; jointly they predict fully.
        cells = [
            {"a": 0, "b": 0, "y": 1.0},
            {"a": 0, "b": 1, "y": 0.0},
            {"a": 1, "b": 0, "y": 0.0},
            {"a": 1, "b": 1, "y": 1.0},
        ]
        main = variance_decomposition(cells, ["a", "b"], response="y", interactions=False)
        assert main.explained["a"] == pytest.approx(0.0)
        assert main.explained["b"] == pytest.approx(0.0)

        both = variance_decomposition(cells, ["a", "b"], response="y", interactions=True)
        assert both.explained["a x b"] == pytest.approx(1.0)

    def test_nan_cells_are_dropped_not_propagated(self):
        cells = [
            {"scope": "x", "sufficiency": 1.0},
            {"scope": "y", "sufficiency": 0.0},
            {"scope": "y", "sufficiency": float("nan")},
        ]
        d = variance_decomposition(cells, ["scope"], interactions=False)
        assert d.n_cells == 2

    def test_unvaried_factor_is_omitted(self):
        cells = [{"model": "gpt2", "scope": s, "sufficiency": v}
                 for s, v in (("a", 1.0), ("b", 0.0))]
        d = variance_decomposition(cells, ["scope", "model"], interactions=False)
        assert "model" not in d.explained

    def test_zero_variance_response_is_handled(self):
        cells = [{"scope": "a", "sufficiency": 0.5}, {"scope": "b", "sufficiency": 0.5}]
        d = variance_decomposition(cells, ["scope"])
        assert d.explained["scope"] == pytest.approx(0.0)


class TestConditionalEffect:
    def test_restricts_to_the_given_protocol(self):
        cells = [
            {"scope": "heads_only", "ablation": "patch", "sufficiency": 0.99},
            {"scope": "heads_and_mlps", "ablation": "patch", "sufficiency": 0.01},
            {"scope": "heads_only", "ablation": "zero", "sufficiency": 0.0},
            {"scope": "heads_and_mlps", "ablation": "zero", "sufficiency": 0.0},
        ]
        eff = conditional_effect(cells, "scope", given={"ablation": "patch"})
        assert eff["heads_only"] == pytest.approx(0.99)
        assert eff["heads_and_mlps"] == pytest.approx(0.01)

    def test_marginal_would_understate_the_effect(self):
        """Why conditioning matters: averaging over zero-ablation halves the gap."""
        cells = [
            {"scope": "heads_only", "ablation": "patch", "sufficiency": 1.0},
            {"scope": "heads_and_mlps", "ablation": "patch", "sufficiency": 0.0},
            {"scope": "heads_only", "ablation": "zero", "sufficiency": 0.0},
            {"scope": "heads_and_mlps", "ablation": "zero", "sufficiency": 0.0},
        ]
        marginal = conditional_effect(cells, "scope")
        conditioned = conditional_effect(cells, "scope", given={"ablation": "patch"})
        assert marginal["heads_only"] - marginal["heads_and_mlps"] == pytest.approx(0.5)
        assert conditioned["heads_only"] - conditioned["heads_and_mlps"] == pytest.approx(1.0)


class TestCohensD:
    def test_large_consistent_shift_has_large_d(self):
        a = [1.0, 1.1, 0.9, 1.05]
        b = [0.0, 0.1, -0.1, 0.05]
        assert cohens_d(a, b) > 5

    def test_zero_difference_is_zero(self):
        a = [0.5, 0.6, 0.4]
        assert cohens_d(a, list(a)) == 0.0
