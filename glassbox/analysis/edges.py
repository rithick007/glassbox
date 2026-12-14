"""Edge-level circuits — which component talks to which, not just which matter.

Why nodes are not enough
------------------------
Everything else in this engine treats a circuit as a *set of components*. That
is how the IOI circuit is usually drawn and it is what ACDC-era tooling scored,
but it throws away the part of the claim that carries the mechanism. "L9H9 and
L8H10 both matter" is a much weaker statement than "L8H10 writes something that
L9H9 reads", and only the second is a story about computation. Edge-level
discovery is the current standard for that reason, and a node-level result now
draws the obvious objection.

It also matters for this project's own finding. Node-level ablation scope —
whether MLPs are ablatable — changes the sufficiency verdict on every task we
tested. Edges make the same question sharper: an edge-level circuit that omits
`MLP8 -> L9H9` is claiming that path carries nothing, which is a testable
claim rather than an omission.

How an edge is scored
---------------------
The residual stream is additive: every component writes into it, and every
downstream component reads the sum. So the "edge" from upstream ``u`` to
downstream ``d`` is the part of ``d``'s input contributed by ``u``. Its
attribution follows the same first-order argument as node-level EAP, applied to
``d``'s input rather than to ``u``'s output:

    score(u -> d)  =  (out_u^clean - out_u^corrupt) · ∂M/∂(in_d)

with the gradient averaged along the corrupt→clean path when ``integrated`` is
set (EAP-IG), for the same reason it is averaged at node level: a single
gradient evaluated at one endpoint mis-ranks components whose effect saturates.

TransformerLens gives us the per-node input hooks this needs — ``hook_q_input``
/ ``hook_k_input`` / ``hook_v_input`` per head, and ``hook_mlp_in`` — but only
when the model is configured to expose them, which costs memory. We turn them
on here and restore the previous setting afterwards, so the rest of the engine
(and the 8 GB budget) is unaffected by importing this module.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from glassbox.analysis.components import Component, label, mlp
from glassbox.analysis.determinism import check_gradient_determinism
from glassbox.analysis.components import head as head_component
from glassbox.session import Session

# An edge is (upstream component, downstream component, which input it feeds).
# The input slot matters: a head reading a name through its value path is doing
# something different from one reading it through its query path, and collapsing
# them loses the distinction that makes edge-level worth the cost.
INPUT_SLOTS = ("q", "k", "v", "mlp")
Edge = tuple[Component, Component, str]


@dataclass
class EdgeScore:
    edge: Edge
    score: float

    @property
    def name(self) -> str:
        u, d, slot = self.edge
        return f"{label(u)} -> {label(d)}.{slot}"


@contextmanager
def _input_hooks_enabled(model):
    """Temporarily expose per-node input hook points.

    These are off by default because they materialise a
    ``[batch, pos, n_heads, d_model]`` tensor per layer, which is exactly the
    kind of thing that turns an 8 GB budget into a swap storm. Restoring the
    previous flags means importing this module cannot silently make every other
    experiment more expensive.
    """
    cfg = model.cfg
    previous = (
        cfg.use_split_qkv_input,
        cfg.use_hook_mlp_in,
        cfg.use_attn_result,
    )
    model.set_use_split_qkv_input(True)
    model.set_use_hook_mlp_in(True)
    model.set_use_attn_result(True)
    try:
        yield
    finally:
        model.set_use_split_qkv_input(previous[0])
        model.set_use_hook_mlp_in(previous[1])
        model.set_use_attn_result(previous[2])


def _upstream_of(layer: int, n_layers: int, n_heads: int) -> list[Component]:
    """Components that can write to the residual stream before ``layer`` reads it.

    Strictly earlier layers only. Within a layer, attention runs before the MLP,
    so a same-layer head is upstream of that layer's MLP but not of its heads.
    Getting this wrong produces edges that violate causality and inflate the
    edge count with impossible paths.
    """
    out: list[Component] = []
    for l in range(layer):
        out += [head_component(l, h) for h in range(n_heads)]
        out.append(mlp(l))
    return out


def edge_attribution(
    session: Session,
    clean_prompt: str,
    corrupt_prompt: str,
    correct: str,
    wrong: str,
    *,
    integrated: bool = True,
    n_steps: int = 6,
    slots: tuple[str, ...] = INPUT_SLOTS,
) -> dict[Edge, float]:
    """Attribution score for every causally-possible edge.

    Args:
        integrated: Average the gradient along the corrupt→clean path (EAP-IG).
        n_steps: Path samples when integrating.
        slots: Which input paths to score. Restricting to ``("v", "mlp")`` is a
            common cheap approximation — the value path carries most of the
            information movement in copying circuits — and roughly halves the
            edge count.

    Returns:
        ``{(upstream, downstream, slot): score}``. Positive means moving the
        upstream component from its corrupt to its clean value, *as seen by
        that downstream input*, raises the metric.
    """
    check_gradient_determinism(session)
    model = session.model
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    clean_tokens = model.to_tokens(clean_prompt)
    corrupt_tokens = model.to_tokens(corrupt_prompt)
    if clean_tokens.shape != corrupt_tokens.shape:
        raise ValueError("clean and corrupt prompts must tokenise to equal length.")

    c = session.to_single_token(correct)
    w = session.to_single_token(wrong)

    with _input_hooks_enabled(model):
        # Per-component *outputs* (what an upstream node writes).
        out_names = [f"blocks.{l}.attn.hook_result" for l in range(n_layers)]
        out_names += [f"blocks.{l}.hook_mlp_out" for l in range(n_layers)]
        # Per-component *inputs* (what a downstream node reads).
        in_names: list[str] = []
        for l in range(n_layers):
            for slot in slots:
                if slot == "mlp":
                    in_names.append(f"blocks.{l}.hook_mlp_in")
                else:
                    in_names.append(f"blocks.{l}.hook_{slot}_input")
        wanted = set(out_names) | set(in_names) | {"blocks.0.hook_resid_pre"}

        with torch.no_grad():
            clean_logits, clean_cache = model.run_with_cache(
                clean_tokens, names_filter=lambda n: n in wanted
            )
            corrupt_logits, corrupt_cache = model.run_with_cache(
                corrupt_tokens, names_filter=lambda n: n in wanted
            )
        clean_diff = float(clean_logits[0, -1, c] - clean_logits[0, -1, w])
        corrupt_diff = float(corrupt_logits[0, -1, c] - corrupt_logits[0, -1, w])
        denom = (clean_diff - corrupt_diff) or 1.0

        grads = _input_gradients(
            model, clean_tokens, c, w, in_names,
            clean_cache["blocks.0.hook_resid_pre"],
            corrupt_cache["blocks.0.hook_resid_pre"],
            integrated=integrated, n_steps=n_steps,
        )

        scores: dict[Edge, float] = {}
        for d_layer in range(n_layers):
            upstream = _upstream_of(d_layer, n_layers, n_heads)
            for slot in slots:
                if slot == "mlp":
                    # The layer's MLP also reads this layer's attention output.
                    downstream_nodes = [(mlp(d_layer), f"blocks.{d_layer}.hook_mlp_in")]
                    up = upstream + [head_component(d_layer, h) for h in range(n_heads)]
                else:
                    name = f"blocks.{d_layer}.hook_{slot}_input"
                    downstream_nodes = [
                        (head_component(d_layer, h), name) for h in range(n_heads)
                    ]
                    up = upstream
                if not up:
                    continue
                for d_index, (d, in_name) in enumerate(downstream_nodes):
                    g = grads.get(in_name)
                    if g is None:
                        continue
                    # Head inputs are [batch, pos, n_heads, d_model]; MLP input
                    # is [batch, pos, d_model].
                    g_d = g[:, :, d[2], :] if g.dim() == 4 else g
                    for u in up:
                        delta = _delta_out(clean_cache, corrupt_cache, u)
                        scores[(u, d, slot)] = float((delta * g_d).sum()) / denom
    return scores


def _delta_out(clean_cache, corrupt_cache, u: Component) -> torch.Tensor:
    """``out_u^clean - out_u^corrupt``, shaped to broadcast against an input grad."""
    kind, layer, index = u
    if kind == "head":
        name = f"blocks.{layer}.attn.hook_result"
        return clean_cache[name][:, :, index, :] - corrupt_cache[name][:, :, index, :]
    name = f"blocks.{layer}.hook_mlp_out"
    return clean_cache[name] - corrupt_cache[name]


def _input_gradients(
    model,
    tokens: torch.Tensor,
    c: int,
    w: int,
    in_names: list[str],
    e_clean: torch.Tensor,
    e_corrupt: torch.Tensor,
    *,
    integrated: bool,
    n_steps: int,
) -> dict[str, torch.Tensor]:
    """Mean ``∂M/∂(node input)`` along the corrupt→clean input path.

    Interpolates the *embedding* rather than every node, for the reason
    documented in ``eap.py``: forcing all nodes onto the path at once measures
    each gradient in a state no single patch produces, and the resulting
    ranking anti-correlated with exact patching.
    """
    alphas = [(k + 0.5) / n_steps for k in range(n_steps)] if integrated else [1.0]
    sums: dict[str, torch.Tensor] = {}

    for alpha in alphas:
        captured: dict[str, torch.Tensor] = {}

        def save(grad, hook):
            captured[hook.name] = (grad[0] if isinstance(grad, tuple) else grad).detach()

        def interp(act, hook):
            return e_corrupt + alpha * (e_clean - e_corrupt)

        model.reset_hooks()
        model.add_hook("blocks.0.hook_resid_pre", interp, dir="fwd")
        for name in in_names:
            model.add_hook(name, save, dir="bwd")

        model.zero_grad(set_to_none=True)
        logits = model(tokens)
        (logits[0, -1, c] - logits[0, -1, w]).backward()
        model.reset_hooks()

        for name, g in captured.items():
            sums[name] = sums.get(name, torch.zeros_like(g)) + g

    return {name: g / len(alphas) for name, g in sums.items()}


def top_edges(scores: dict[Edge, float], k: int = 20) -> list[EdgeScore]:
    """The ``k`` highest-scoring edges, as readable rows."""
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [EdgeScore(edge=e, score=v) for e, v in ranked]


def edges_to_nodes(scores: dict[Edge, float], k: int) -> list[Component]:
    """Collapse a top-k edge set to the node set it touches.

    Useful for two things: comparing an edge-level result against the
    node-level circuits the rest of the engine scores, and checking whether
    edge-level discovery actually finds *different* components or merely a
    finer description of the same ones.
    """
    nodes: list[Component] = []
    seen = set()
    for es in top_edges(scores, k):
        u, d, _ = es.edge
        for n in (u, d):
            if n not in seen:
                seen.add(n)
                nodes.append(n)
    return nodes
