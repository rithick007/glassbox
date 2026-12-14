"""Attention extraction — the first interpretability technique in Glass Box.

An attention head, at every query position, produces a probability distribution
over all earlier positions: "how much should I read from each previous token?"
Collecting those distributions for every layer and head gives us the raw
material for the attention-heatmap visualizations.

The key TransformerLens idea used here is ``run_with_cache``: it runs a normal
forward pass but also records every internal activation into a cache object we
can index by name.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformer_lens import HookedTransformer


@dataclass
class AttentionResult:
    """One forward pass worth of attention data.

    Attributes:
        prompt: The input string.
        tokens: The string form of each token (includes the BOS token).
        patterns: A tensor of shape ``[n_layers, n_heads, seq, seq]``. Entry
            ``[l, h, q, k]`` is how much head ``h`` in layer ``l`` attends from
            query position ``q`` to key position ``k``. For each ``(l, h, q)``
            the values over ``k`` sum to 1.
    """

    prompt: str
    tokens: list[str]
    patterns: torch.Tensor

    @property
    def n_layers(self) -> int:
        return self.patterns.shape[0]

    @property
    def n_heads(self) -> int:
        return self.patterns.shape[1]

    @property
    def seq_len(self) -> int:
        return self.patterns.shape[2]


@torch.no_grad()
def extract_attention(model: HookedTransformer, prompt: str) -> AttentionResult:
    """Run ``model`` on ``prompt`` and collect attention patterns for all layers.

    ``torch.no_grad`` is used because we only read activations here — no
    gradients are needed, and skipping them saves memory.
    """
    tokens = model.to_tokens(prompt)  # shape [1, seq]; a BOS token is prepended
    _, cache = model.run_with_cache(tokens)

    per_layer = []
    for layer in range(model.cfg.n_layers):
        # cache["pattern", layer] has shape [batch, n_heads, query, key].
        # We drop the batch dimension (a single prompt was passed).
        per_layer.append(cache["pattern", layer][0])
    patterns = torch.stack(per_layer, dim=0).cpu()  # [n_layers, n_heads, seq, seq]

    return AttentionResult(
        prompt=prompt,
        tokens=model.to_str_tokens(prompt),
        patterns=patterns,
    )


def head_metrics(result: AttentionResult) -> list[dict]:
    """Compute simple per-head attention metrics for sanity checks.

    For each ``(layer, head)``, averaged over query positions, we measure:

    * ``prev_token`` — attention mass on the *immediately preceding* token. A
      head with a high value here is behaving like a classic "previous-token
      head", a well-documented and easily recognisable pattern.
    * ``first_token`` — attention on the first token (the BOS token often acts
      as an "attention sink" that heads dump probability onto).
    * ``self`` — attention a token places on itself (the matrix diagonal).

    These three numbers are a quick, interpretable way to confirm the
    extraction works and to spot recognisable head behaviours at a glance.
    """
    patterns = result.patterns  # [L, H, S, S]
    n_layers, n_heads, seq_len, _ = patterns.shape

    metrics: list[dict] = []
    for layer in range(n_layers):
        for head in range(n_heads):
            p = patterns[layer, head]  # [S, S]
            self_attn = p.diagonal().mean().item()
            first_attn = p[:, 0].mean().item()
            # diagonal(offset=-1) gives entries p[q, q-1] = query -> previous key
            prev_attn = p.diagonal(offset=-1).mean().item() if seq_len > 1 else 0.0
            metrics.append(
                {
                    "layer": layer,
                    "head": head,
                    "prev_token": round(prev_attn, 4),
                    "first_token": round(first_attn, 4),
                    "self": round(self_attn, 4),
                }
            )
    return metrics
