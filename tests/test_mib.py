"""MIB export format.

These tests are written against the real submission example shipped in
MIB-circuit-track (`circuits/ioi-eap-ig.json`), not against an assumption about
what the format probably is. A submission whose node names are subtly wrong
does not error -- it scores zero, silently -- so the naming is worth pinning.
"""

from __future__ import annotations

import json

import pytest

from glassbox.analysis.components import head, mlp
from glassbox.analysis.mib import (
    edge_scores_from_glassbox,
    node_name,
    parse_node_name,
    to_mib_graph,
    write_mib_circuit,
)


class FakeCfg:
    n_layers = 3
    n_heads = 4
    d_model = 16
    parallel_attn_mlp = False


class TestNodeNames:
    def test_head_name_matches_mib(self):
        assert node_name(head(9, 9)) == "a9.h9"

    def test_mlp_name_matches_mib(self):
        # The whole point of the paper is that MLPs are nodes; if this name is
        # wrong the MLP half of every submission is discarded.
        assert node_name(mlp(0)) == "m0"

    @pytest.mark.parametrize("component", [head(0, 0), head(11, 7), mlp(5)])
    def test_round_trip(self, component):
        assert parse_node_name(node_name(component)) == component

    def test_endpoints_have_no_component(self):
        assert parse_node_name("input") is None
        assert parse_node_name("logits") is None

    def test_unknown_name_is_an_error_not_a_guess(self):
        with pytest.raises(ValueError):
            parse_node_name("layer9head9")


class TestGraph:
    def test_every_node_is_present_and_flagged(self):
        g = to_mib_graph(FakeCfg, [head(1, 2)])
        # input + logits + 3 layers x (4 heads + 1 MLP)
        assert len(g["nodes"]) == 2 + 3 * 5
        assert g["nodes"]["a1.h2"]["in_graph"] is True
        assert g["nodes"]["a1.h3"]["in_graph"] is False

    def test_endpoints_are_always_in_graph(self):
        g = to_mib_graph(FakeCfg, [head(1, 2)])
        assert g["nodes"]["input"]["in_graph"] is True
        assert g["nodes"]["logits"]["in_graph"] is True

    def test_mlps_in_the_circuit_are_marked(self):
        g = to_mib_graph(FakeCfg, [mlp(0), head(2, 1)])
        assert g["nodes"]["m0"]["in_graph"] is True
        assert g["nodes"]["m1"]["in_graph"] is False

    def test_cfg_records_parallel_attn_mlp(self):
        # GPT-2 is serial, Pythia is parallel, and MIB needs to know which
        # because it changes which edges exist at all.
        g = to_mib_graph(FakeCfg, [])
        assert g["cfg"]["parallel_attn_mlp"] is False

    def test_scores_are_attached_when_given(self):
        g = to_mib_graph(FakeCfg, [head(1, 2)],
                         edge_scores={"m0->a1.h2<v>": 0.5})
        assert g["edges"]["m0->a1.h2<v>"]["score"] == 0.5
        assert g["edges"]["m0->a1.h2<v>"]["in_graph"] is True

    def test_output_is_json_serialisable(self, tmp_path):
        g = to_mib_graph(FakeCfg, [head(0, 0), mlp(2)])
        path = write_mib_circuit(tmp_path / "sub.json", g)
        reloaded = json.loads(path.read_text())
        assert reloaded["nodes"]["m2"]["in_graph"] is True


class TestEdgeTranslation:
    def test_slotted_edge(self):
        out = edge_scores_from_glassbox([("L0MLP -> L9H9.v", 0.14)])
        assert out == {"m0->a9.h9<v>": 0.14}

    def test_mlp_to_mlp_edge_has_no_slot(self):
        out = edge_scores_from_glassbox([("L0MLP -> L1MLP.mlp", 0.06)])
        assert out == {"m0->m1": 0.06}

    def test_head_to_head_edge(self):
        out = edge_scores_from_glassbox([("L7H10 -> L10H0.q", -0.02)])
        assert out == {"a7.h10->a10.h0<q>": -0.02}

    def test_many_edges_keep_their_scores(self):
        out = edge_scores_from_glassbox(
            [("L0MLP -> L9H9.v", 1.0), ("L9H9 -> L10MLP.mlp", 2.0)]
        )
        assert out["m0->a9.h9<v>"] == 1.0
        assert out["a9.h9->m10"] == 2.0
