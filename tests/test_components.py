"""Unit tests for the component abstraction and the two ablation bugs it fixed.

The mean- and resample-ablation definitions live in one place now precisely so
they can be tested once. Both were wrong before, and both wrong versions
produce plausible-looking numbers — the kind of bug that survives review
because nothing crashes.
"""

from __future__ import annotations

import pytest
import torch

from glassbox.analysis.components import (
    Ablator,
    _mean_resample,
    all_components,
    build_replacements,
    cache_filter,
    head,
    hook_name,
    label,
    mlp,
    parse_components,
    validate,
)


class FakeCfg:
    n_layers = 3
    n_heads = 4


class TestParsing:
    def test_legacy_head_pairs_still_work(self):
        """The API, the frontend and every existing script pass [layer, head]."""
        assert parse_components([[9, 9], (10, 0)]) == [("head", 9, 9), ("head", 10, 0)]

    def test_mlp_two_and_three_element_forms(self):
        assert parse_components([["mlp", 5]]) == [("mlp", 5, -1)]
        assert parse_components([("mlp", 5, -1)]) == [("mlp", 5, -1)]

    def test_mixed_circuit(self):
        assert parse_components([[9, 9], ["mlp", 8]]) == [("head", 9, 9), ("mlp", 8, -1)]

    def test_unknown_kind_names_the_valid_ones(self):
        with pytest.raises(ValueError, match="unknown component kind"):
            parse_components([("neuron", 1, 2)])

    def test_bare_string_is_rejected(self):
        with pytest.raises(ValueError, match="bare string"):
            parse_components(["mlp"])

    def test_labels_are_readable(self):
        assert label(head(9, 9)) == "L9H9"
        assert label(mlp(8)) == "L8MLP"


class TestValidation:
    # These messages are read by an LLM agent mid-run and by a human debugging
    # a twenty-component circuit, so they must say the valid range *and* which
    # entry was wrong. An agent that only learns "something was out of range"
    # cannot correct itself, and the episode dies on a formatting slip.
    def test_out_of_range_layer_says_the_limit(self):
        with pytest.raises(ValueError, match=r"valid layers are 0\.\.2"):
            validate(FakeCfg, [head(9, 0)])

    def test_out_of_range_layer_names_the_component(self):
        with pytest.raises(ValueError, match=r"\('head', 9, 0\)"):
            validate(FakeCfg, [head(9, 0)])

    def test_out_of_range_head_says_the_limit(self):
        with pytest.raises(ValueError, match=r"valid heads are 0\.\.3"):
            validate(FakeCfg, [head(0, 9)])

    def test_negative_layer_is_rejected(self):
        # The failure that actually killed an agent run: an MLP written as
        # ["mlp", -1], presumably meaning "the last one".
        with pytest.raises(ValueError, match="valid layers"):
            validate(FakeCfg, [mlp(-1)])

    def test_valid_components_pass(self):
        validate(FakeCfg, [head(2, 3), mlp(0)])


class TestUniverse:
    def test_includes_mlps_by_default(self):
        comps = all_components(FakeCfg)
        assert len(comps) == 3 * 4 + 3
        assert mlp(1) in comps

    def test_can_be_restricted_to_heads(self):
        comps = all_components(FakeCfg, include_mlps=False)
        assert len(comps) == 3 * 4
        assert mlp(1) not in comps

    def test_hook_names(self):
        assert hook_name(head(5, 2)) == "blocks.5.attn.hook_z"
        assert hook_name(mlp(5)) == "blocks.5.hook_mlp_out"

    def test_cache_filter_tracks_the_scope(self):
        with_mlps, heads_only = cache_filter(), cache_filter(include_mlps=False)
        assert with_mlps("blocks.0.hook_mlp_out")
        assert not heads_only("blocks.0.hook_mlp_out")
        assert with_mlps("blocks.0.attn.hook_z") and heads_only("blocks.0.attn.hook_z")


class TestMeanAblation:
    """Mean ablation must average over batch only, never over position."""

    def _cache(self) -> dict:
        # [batch=2, seq=3, heads=4, d_head=2]; position 0 and 2 differ sharply,
        # which is exactly the structure a position-collapsing mean destroys.
        z = torch.zeros(2, 3, 4, 2)
        z[:, 0] = 1.0
        z[:, 1] = 2.0
        z[:, 2] = 30.0
        return {"blocks.0.attn.hook_z": z}

    def test_mean_preserves_position_structure(self):
        reps = build_replacements(
            self._cache(), FakeCfg, "mean", include_mlps=False
        )
        r = reps["blocks.0.attn.hook_z"]
        # Each position keeps its own mean rather than being flattened to the
        # grand mean of 11.0.
        assert r[0, 0, 0, 0].item() == pytest.approx(1.0)
        assert r[0, 1, 0, 0].item() == pytest.approx(2.0)
        assert r[0, 2, 0, 0].item() == pytest.approx(30.0)

    def test_the_old_behaviour_would_have_collapsed_it(self):
        """Guard against a regression to the grand mean."""
        reps = build_replacements(self._cache(), FakeCfg, "mean", include_mlps=False)
        r = reps["blocks.0.attn.hook_z"]
        grand = (1.0 + 2.0 + 30.0) / 3
        assert r[0, 0, 0, 0].item() != pytest.approx(grand)

    def test_mean_is_over_batch(self):
        z = torch.zeros(2, 1, 1, 1)
        z[0] = 0.0
        z[1] = 10.0
        reps = build_replacements(
            {"blocks.0.attn.hook_z": z}, FakeCfg, "mean", include_mlps=False
        )
        assert reps["blocks.0.attn.hook_z"][0, 0, 0, 0].item() == pytest.approx(5.0)

    def test_shape_is_preserved(self):
        cache = self._cache()
        reps = build_replacements(cache, FakeCfg, "mean", include_mlps=False)
        assert reps["blocks.0.attn.hook_z"].shape == cache["blocks.0.attn.hook_z"].shape


class TestResampleAblation:
    def test_averages_multiple_derangements(self):
        z = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1, 1)
        out = _mean_resample(z, n_resamples=4, seed=0)
        # Every draw is a derangement, so no element can keep its own value...
        assert out.shape == z.shape
        # ...and the average over draws pulls each toward the mean of the others.
        assert not torch.allclose(out, z)

    def test_no_element_is_ever_paired_with_itself(self):
        z = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1)
        for seed in range(5):
            out = _mean_resample(z, n_resamples=1, seed=seed)
            assert not torch.any(out == z), "a derangement must have no fixed points"

    def test_deterministic_given_a_seed(self):
        z = torch.arange(5, dtype=torch.float32).reshape(5, 1, 1, 1)
        assert torch.equal(
            _mean_resample(z, n_resamples=3, seed=7),
            _mean_resample(z, n_resamples=3, seed=7),
        )

    def test_batch_of_one_degrades_to_identity(self):
        """With no other prompt to swap in, resampling is not an intervention."""
        z = torch.ones(1, 2, 3, 4)
        assert torch.equal(_mean_resample(z, n_resamples=4, seed=0), z)


class TestZeroAndPatch:
    def test_zero_signals_the_hook_with_none(self):
        reps = build_replacements(
            {"blocks.0.attn.hook_z": torch.ones(2, 2, 4, 2)},
            FakeCfg, "zero", include_mlps=False,
        )
        assert reps["blocks.0.attn.hook_z"] is None

    def test_patch_passes_the_corrupt_activations_through(self):
        z = torch.ones(2, 2, 4, 2) * 3
        reps = build_replacements(
            {"blocks.0.attn.hook_z": z}, FakeCfg, "patch", include_mlps=False
        )
        assert torch.equal(reps["blocks.0.attn.hook_z"], z)

    def test_unknown_ablation_lists_the_valid_ones(self):
        with pytest.raises(ValueError, match="ablation must be one of"):
            build_replacements({}, FakeCfg, "nonsense")


class TestAblatorHooks:
    """The hook must touch exactly the requested components and nothing else."""

    class _FakeModel:
        def __init__(self):
            self.captured = {}

        def run_with_hooks(self, tokens, fwd_hooks):
            for name, fn in fwd_hooks:
                if "attn" in name:
                    act = torch.ones(1, 2, 4, 2)
                else:
                    act = torch.ones(1, 2, 8)
                self.captured[name] = fn(act, None)
            return torch.zeros(1, 2, 5)

    def test_only_named_heads_are_overwritten(self):
        model = self._FakeModel()
        reps = {"blocks.0.attn.hook_z": torch.zeros(1, 2, 4, 2)}
        Ablator(model, torch.zeros(1, 2, dtype=torch.long), reps).run(
            [head(0, 1), head(0, 3)]
        )
        z = model.captured["blocks.0.attn.hook_z"]
        assert z[0, 0, 1, 0] == 0 and z[0, 0, 3, 0] == 0  # replaced
        assert z[0, 0, 0, 0] == 1 and z[0, 0, 2, 0] == 1  # untouched

    def test_mlp_replaces_the_whole_tensor(self):
        model = self._FakeModel()
        reps = {"blocks.1.hook_mlp_out": torch.zeros(1, 2, 8)}
        Ablator(model, torch.zeros(1, 2, dtype=torch.long), reps).run([mlp(1)])
        assert torch.all(model.captured["blocks.1.hook_mlp_out"] == 0)

    def test_zero_ablation_writes_zeros_for_mlps(self):
        model = self._FakeModel()
        Ablator(model, torch.zeros(1, 2, dtype=torch.long), {"blocks.1.hook_mlp_out": None}).run(
            [mlp(1)]
        )
        assert torch.all(model.captured["blocks.1.hook_mlp_out"] == 0)
