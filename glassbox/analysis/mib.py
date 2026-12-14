"""Export circuits in the MIB benchmark's format.

Why this module exists
----------------------
The paper's limitation section previously said "no score on MIB is reported"
and left it there. That is honest but not useful: it tells a reader the gap
exists without making it any smaller. This module makes submission a
conversion rather than a project.

What was learned from reading MIB
---------------------------------
MIB's node vocabulary is ``a{layer}.h{head}`` for attention heads and
``m{layer}`` for MLPs, with ``input`` and ``logits`` as endpoints. **MLPs are
first-class nodes in its graph**, so MIB's own evaluation ablates them. That is
worth stating in the paper, because it means the benchmark already uses the
wider ablation scope this work recommends, while much of the literature the
benchmark exists to compare uses the narrower one. Numbers from the two are
therefore not on a common scale -- which is the paper's argument, demonstrated
against a third-party artifact rather than asserted.

Format (from MIB-circuit-track/circuits/ioi-eap-ig.json)::

    {
      "cfg":   {"n_layers": 12, "n_heads": 12, "parallel_attn_mlp": false, ...},
      "nodes": {"input": {"in_graph": true}, "a0.h0": {"in_graph": false}, ...},
      "edges": {"input->a0.h0<q>": {"score": -0.0003, "in_graph": false}, ...}
    }

Scores are optional for a binary-membership submission and required for an
importance-score submission; MIB accepts either.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from glassbox.analysis.components import Component

__all__ = ["node_name", "parse_node_name", "to_mib_graph", "write_mib_circuit"]

# MIB writes attention head inputs as <q>, <k>, <v>; MLP inputs are unslotted.
SLOTS = ("q", "k", "v")


def node_name(component: Component) -> str:
    """``("head", 9, 9) -> "a9.h9"``; ``("mlp", 5, -1) -> "m5"``."""
    kind, layer, index = component
    return f"a{layer}.h{index}" if kind == "head" else f"m{layer}"


def parse_node_name(name: str) -> Component | None:
    """Inverse of :func:`node_name`; ``None`` for ``input``/``logits``."""
    if name in ("input", "logits"):
        return None
    if name.startswith("a") and ".h" in name:
        layer, head = name[1:].split(".h")
        return ("head", int(layer), int(head))
    if name.startswith("m"):
        return ("mlp", int(name[1:]), -1)
    raise ValueError(f"unrecognised MIB node name {name!r}")


def _all_node_names(n_layers: int, n_heads: int) -> list[str]:
    """Every node MIB expects, in its order: input, then per layer, then logits."""
    names = ["input"]
    for layer in range(n_layers):
        names += [f"a{layer}.h{head}" for head in range(n_heads)]
        names.append(f"m{layer}")
    names.append("logits")
    return names


def to_mib_graph(
    cfg,
    circuit: Sequence[Component],
    *,
    edge_scores: Mapping[str, float] | None = None,
    include_all_nodes: bool = True,
) -> dict:
    """Build a MIB-format graph dict from a circuit.

    Args:
        cfg: A HookedTransformer config (needs ``n_layers`` and ``n_heads``).
        circuit: The components in the circuit; everything else is marked
            ``in_graph: false``. MLPs included -- see the module docstring for
            why that is the point rather than an implementation detail.
        edge_scores: Optional ``{"m0->a9.h9<v>": score}`` from
            :mod:`glassbox.analysis.edges`. When given, the submission carries
            importance scores; when omitted it is a binary-membership circuit,
            both of which MIB accepts.
        include_all_nodes: Emit every node with an explicit ``in_graph`` flag,
            which is what MIB's loader expects. Turning this off produces a
            sparse dict useful for eyeballing but not for submission.

    Returns:
        A dict ready for :func:`json.dump`.
    """
    in_circuit = {node_name(c) for c in circuit}
    names = _all_node_names(cfg.n_layers, cfg.n_heads)
    nodes = {
        name: {"in_graph": name in in_circuit or name in ("input", "logits")}
        for name in names
        if include_all_nodes or name in in_circuit
    }

    edges: dict[str, dict] = {}
    if edge_scores:
        for edge, score in edge_scores.items():
            edges[edge] = {"score": float(score), "in_graph": True}

    return {
        "cfg": {
            "n_layers": int(cfg.n_layers),
            "n_heads": int(cfg.n_heads),
            # GPT-2 runs attention and MLP in series; Pythia and GPT-J run them
            # in parallel, and MIB needs to know which, because it changes
            # which edges are even possible.
            "parallel_attn_mlp": bool(getattr(cfg, "parallel_attn_mlp", False)),
            "d_model": int(getattr(cfg, "d_model", 0)),
        },
        "nodes": nodes,
        "edges": edges,
    }


def edge_scores_from_glassbox(edges: Iterable[tuple[str, float]]) -> dict[str, float]:
    """Translate this project's edge labels into MIB's.

    Glass Box writes ``"L0MLP -> L9H9.v"``; MIB writes ``"m0->a9.h9<v>"``. The
    information is identical, so this is a rename rather than a conversion --
    but getting it wrong would produce a submission that silently scores zero,
    so it is a named function with tests rather than an inline f-string.
    """
    out: dict[str, float] = {}
    for edge, score in edges:
        src, _, dst = edge.partition(" -> ")
        slot = None
        if "." in dst:
            dst, _, slot = dst.partition(".")
        src_name = node_name(_from_glassbox_label(src))
        dst_name = node_name(_from_glassbox_label(dst))
        if slot in SLOTS:
            out[f"{src_name}->{dst_name}<{slot}>"] = float(score)
        else:
            out[f"{src_name}->{dst_name}"] = float(score)
    return out


def _from_glassbox_label(text: str) -> Component:
    """``"L9H9" -> ("head", 9, 9)``; ``"L0MLP" -> ("mlp", 0, -1)``."""
    text = text.strip()
    if text.endswith("MLP"):
        return ("mlp", int(text[1:-3]), -1)
    layer, _, head = text[1:].partition("H")
    return ("head", int(layer), int(head))


def write_mib_circuit(path: str | Path, graph: dict) -> Path:
    """Write a MIB submission file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, indent=1))
    return path
