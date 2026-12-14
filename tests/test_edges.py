"""Unit tests for edge-level circuit logic that needs no model.

The expensive, model-dependent part of ``edges.py`` is the gradient plumbing.
The part that is easy to get silently wrong is the *causal structure*: which
components can possibly feed which. An off-by-one there produces edges that run
backwards in time, and nothing crashes — you just get a circuit diagram with
impossible arrows in it and an inflated edge count.
"""

from __future__ import annotations

import pytest

from glassbox.analysis.components import head, mlp
from glassbox.analysis.edges import (
    EdgeScore,
    _upstream_of,
    edges_to_nodes,
    top_edges,
)


class TestCausalStructure:
    def test_layer_zero_has_no_upstream(self):
        """Nothing writes to the residual stream before the first layer reads it."""
        assert _upstream_of(0, n_layers=4, n_heads=2) == []

    def test_upstream_is_strictly_earlier_layers(self):
        up = _upstream_of(2, n_layers=4, n_heads=2)
        assert all(layer < 2 for _, layer, _ in up)

    def test_upstream_includes_both_heads_and_mlps(self):
        up = _upstream_of(2, n_layers=4, n_heads=2)
        assert head(0, 0) in up and head(1, 1) in up
        assert mlp(0) in up and mlp(1) in up

    def test_no_self_edges(self):
        """A head cannot read its own output."""
        up = _upstream_of(3, n_layers=4, n_heads=2)
        assert head(3, 0) not in up
        assert mlp(3) not in up

    def test_count_is_exactly_layers_times_components(self):
        # 2 earlier layers x (2 heads + 1 mlp)
        assert len(_upstream_of(2, n_layers=6, n_heads=2)) == 2 * 3

    def test_upstream_grows_monotonically_with_depth(self):
        sizes = [len(_upstream_of(l, n_layers=5, n_heads=3)) for l in range(5)]
        assert sizes == sorted(sizes)
        assert sizes[0] == 0


class TestEdgeRanking:
    def _scores(self) -> dict:
        return {
            (head(0, 1), head(9, 9), "v"): 0.9,
            (mlp(8), head(9, 9), "v"): 0.5,
            (head(0, 1), head(9, 6), "q"): 0.2,
            (head(2, 2), mlp(5), "mlp"): -0.7,
        }

    def test_top_edges_are_sorted_descending(self):
        top = top_edges(self._scores(), k=3)
        assert [e.score for e in top] == [0.9, 0.5, 0.2]

    def test_top_edges_respects_k(self):
        assert len(top_edges(self._scores(), k=2)) == 2

    def test_negative_edges_rank_last(self):
        """Suppressive paths are real; they must not be silently promoted."""
        top = top_edges(self._scores(), k=4)
        assert top[-1].score == pytest.approx(-0.7)

    def test_edge_name_is_readable(self):
        es = EdgeScore(edge=(mlp(8), head(9, 9), "v"), score=0.5)
        assert es.name == "L8MLP -> L9H9.v"

    def test_input_slot_is_preserved(self):
        """A head reading via q is doing something different from via v."""
        names = {e.name for e in top_edges(self._scores(), k=4)}
        assert "L0H1 -> L9H9.v" in names
        assert "L0H1 -> L9H6.q" in names


class TestEdgesToNodes:
    def test_collapses_to_the_touched_node_set(self):
        scores = {
            (head(0, 1), head(9, 9), "v"): 0.9,
            (mlp(8), head(9, 9), "v"): 0.5,
        }
        nodes = edges_to_nodes(scores, k=2)
        assert set(nodes) == {head(0, 1), head(9, 9), mlp(8)}

    def test_deduplicates_shared_endpoints(self):
        """L9H9 is the target of both edges and must appear once."""
        scores = {
            (head(0, 1), head(9, 9), "v"): 0.9,
            (mlp(8), head(9, 9), "v"): 0.5,
        }
        nodes = edges_to_nodes(scores, k=2)
        assert len(nodes) == len(set(nodes)) == 3

    def test_respects_k(self):
        scores = {
            (head(0, 1), head(9, 9), "v"): 0.9,
            (mlp(8), head(9, 6), "v"): 0.5,
            (head(3, 3), head(7, 7), "q"): 0.1,
        }
        assert set(edges_to_nodes(scores, k=1)) == {head(0, 1), head(9, 9)}

    def test_empty_input(self):
        assert edges_to_nodes({}, k=5) == []
