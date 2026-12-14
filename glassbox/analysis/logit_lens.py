"""Logit lens — watch a prediction crystallise, layer by layer.

The idea (Nostalgebraist, 2020)
-------------------------------
The model's final answer is produced by taking the residual stream after the
last layer, normalising it, and multiplying by the unembedding matrix ``W_U`` to
get logits. The **logit lens** asks a simple but illuminating question: what if
we apply that *same* final read-out to the residual stream after layer 0, after
layer 1, ... after every layer?

Because every layer only ever *adds* to the residual stream, doing this lets us
decode the model's "current best guess" at each depth. You typically see the
right answer be noise in early layers, then snap into focus in the middle/late
layers. It's the closest thing we have to watching the model think.

Caveat (so you can defend it)
-----------------------------
The logit lens is an *approximation*: early-layer activations weren't trained to
be read by the final unembedding, so the projection is a bit unfair to them.
The "tuned lens" fixes this by learning a small per-layer transform. We start
with the plain logit lens because it needs no training and is exact about what
it shows: "the answer this residual state would give if it were the last one."
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from glassbox.session import Session


@dataclass
class LayerPrediction:
    """The model's top guesses at one depth (one layer's residual stream).

    Attributes:
        label: Which residual state this is, e.g. ``"embed"`` or ``"5_resid_post"``.
        top_tokens: The ``top_k`` most likely next tokens at this depth.
        top_probs: Their probabilities (aligned with ``top_tokens``).
        target_prob: If a target token was supplied, its probability here.
        target_rank: If a target token was supplied, its rank (0 = top guess).
    """

    label: str
    top_tokens: list[str]
    top_probs: list[float]
    target_prob: float | None = None
    target_rank: int | None = None


@dataclass
class LogitLensResult:
    prompt: str
    target: str | None
    layers: list[LayerPrediction]

    def as_table(self) -> str:
        """A compact text table — great for the demo script and quick reading."""
        rows = []
        header = f"{'depth':<16} {'top-1':<14} {'p':>6}"
        if self.target is not None:
            header += f"   {'p(' + self.target.strip() + ')':>10}  rank"
        rows.append(header)
        rows.append("-" * len(header))
        for lp in self.layers:
            row = f"{lp.label:<16} {lp.top_tokens[0]!r:<14} {lp.top_probs[0]*100:5.1f}%"
            if self.target is not None:
                rank = "—" if lp.target_rank is None else str(lp.target_rank)
                row += f"   {lp.target_prob*100:9.2f}%  {rank:>4}"
            rows.append(row)
        return "\n".join(rows)


@torch.no_grad()
def logit_lens(
    session: Session,
    prompt: str,
    *,
    target: str | None = None,
    top_k: int = 5,
    position: int = -1,
) -> LogitLensResult:
    """Decode the residual stream at every layer through the final read-out.

    Args:
        session: The shared model session.
        prompt: Text to analyse.
        target: Optional word (e.g. ``" Paris"``) to track across layers — you'll
            see its probability climb as the model commits to it.
        top_k: How many candidate tokens to record per layer.
        position: Sequence position to decode. Default ``-1`` = the next-token
            prediction (the position that predicts what follows the prompt).

    Returns:
        A :class:`LogitLensResult` with one :class:`LayerPrediction` per depth,
        ordered from the embedding up through the final layer.
    """
    model = session.model
    _, cache = session.run_with_cache(prompt)

    # accumulated_resid gives the residual stream *accumulated up to* each layer,
    # i.e. embed, then resid_post for layers 0..n-1, all at our chosen position.
    # return_labels gives us nice names like "0_resid_post".
    accumulated, labels = cache.accumulated_resid(
        layer=-1, incl_mid=False, pos_slice=position, return_labels=True
    )
    # Apply the model's final LayerNorm so the projection matches how the real
    # read-out works, then unembed to vocabulary logits.
    scaled = cache.apply_ln_to_stack(accumulated, layer=-1, pos_slice=position)
    logits = scaled @ model.W_U  # [n_components, batch=1, d_vocab]
    # A single prompt was passed, but the batch dimension survives the slice;
    # drop it so each row is one depth's vocabulary logits.
    if logits.ndim == 3:
        logits = logits[:, 0, :]
    probs = logits.softmax(dim=-1)  # [n_components, d_vocab]

    target_id = session.to_single_token(target) if target is not None else None

    layers: list[LayerPrediction] = []
    for i, label in enumerate(labels):
        layer_probs = probs[i]
        top = layer_probs.topk(top_k)
        top_tokens = [session.str_token(int(t)) for t in top.indices]
        top_probs = [float(p) for p in top.values]

        target_prob = target_rank = None
        if target_id is not None:
            target_prob = float(layer_probs[target_id])
            # rank = how many tokens are strictly more probable than the target
            target_rank = int((layer_probs > layer_probs[target_id]).sum())

        layers.append(
            LayerPrediction(
                label=label,
                top_tokens=top_tokens,
                top_probs=top_probs,
                target_prob=target_prob,
                target_rank=target_rank,
            )
        )

    return LogitLensResult(prompt=prompt, target=target, layers=layers)
