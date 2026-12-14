"""Sparse Autoencoders (SAEs) — reading the model's mind in human concepts.

The polysemantic-neuron problem
-------------------------------
You might hope each neuron in the model means one thing ("this fires for dogs").
In reality neurons are **polysemantic**: a single neuron fires for an unrelated
jumble (dogs, the letter Q, and legal language), because the model packs more
concepts into its activation space than it has dimensions — a trick called
*superposition*.

The SAE fix (Anthropic, "Towards Monosemanticity", 2023)
--------------------------------------------------------
A sparse autoencoder learns to re-express a layer's activation vector as a
sparse combination of a *much larger* set of directions — tens of thousands of
**features**. Because of the sparsity pressure, each feature tends to be
**monosemantic**: it stands for one human-recognisable concept ("Golden Gate
Bridge", "Python code", "text in French"). So instead of staring at 768 muddy
neurons, we get a short list of clean concepts that are active right now.

We use *pretrained* SAEs (Joseph Bloom's ``gpt2-small-res-jb`` set, one SAE per
layer's residual stream) via the ``sae_lens`` library — training our own would
need far more compute than an 8 GB laptop has. We load one SAE at a time and
free it, to stay inside the memory budget.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field

import torch

from glassbox.session import Session

# The pretrained SAE set we use: residual-stream SAEs for every layer of
# GPT-2 small, ~24k features each, with Neuronpedia descriptions available.
SAE_RELEASE = "gpt2-small-res-jb"
NEURONPEDIA_SET = "res-jb"  # how this release is named on neuronpedia.org


def _sae_id_for_layer(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_pre"


@dataclass
class Feature:
    """One active SAE feature at a position."""

    index: int
    activation: float
    label: str | None = None  # human description from Neuronpedia, if fetched
    neuronpedia_url: str = ""


@dataclass
class SAEDecomposition:
    prompt: str
    layer: int
    position: int
    token: str
    features: list[Feature] = field(default_factory=list)

    def as_table(self) -> str:
        rows = [f"top features at layer {self.layer}, token {self.token!r}:"]
        for f in self.features:
            label = f" — {f.label}" if f.label else ""
            rows.append(f"  #{f.index:<6} act={f.activation:6.2f}{label}")
        return "\n".join(rows)


class SAEBank:
    """Loads and caches pretrained SAEs on demand (memory-conscious).

    Keeps at most ``max_loaded`` SAEs resident; loading another evicts the
    least-recently-used one. On an 8 GB machine keep this to 1–2.
    """

    def __init__(self, session: Session, *, max_loaded: int = 2) -> None:
        self.session = session
        self.max_loaded = max_loaded
        self._loaded: dict[int, object] = {}
        self._order: list[int] = []

    def get(self, layer: int):
        if layer in self._loaded:
            self._order.remove(layer)
            self._order.append(layer)
            return self._loaded[layer]

        from sae_lens import SAE  # imported lazily — heavy dependency

        result = SAE.from_pretrained(
            release=SAE_RELEASE,
            sae_id=_sae_id_for_layer(layer),
            device=self.session.device,
        )
        # sae_lens has returned either an SAE or a (sae, cfg, sparsity) tuple
        # across versions — handle both.
        sae = result[0] if isinstance(result, tuple) else result
        sae.eval()

        self._loaded[layer] = sae
        self._order.append(layer)
        while len(self._order) > self.max_loaded:
            evict = self._order.pop(0)
            del self._loaded[evict]
        return sae

    def clear(self) -> None:
        self._loaded.clear()
        self._order.clear()


def _fetch_neuronpedia_label(layer: int, feature: int, *, timeout: float = 4.0) -> str | None:
    """Best-effort: fetch a feature's human description from Neuronpedia.

    Returns ``None`` on any failure (offline, rate-limited, missing) so callers
    degrade gracefully — the feature index and activation are still useful.
    """
    url = (
        f"https://www.neuronpedia.org/api/feature/"
        f"gpt2-small/{layer}-{NEURONPEDIA_SET}/{feature}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "glassbox"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        explanations = data.get("explanations") or []
        if explanations:
            return explanations[0].get("description")
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
        return None
    return None


@torch.no_grad()
def decompose(
    session: Session,
    prompt: str,
    layer: int,
    *,
    bank: SAEBank | None = None,
    top_k: int = 10,
    position: int = -1,
    fetch_labels: bool = False,
) -> SAEDecomposition:
    """Decompose the residual stream at ``layer``/``position`` into SAE features.

    Args:
        layer: Which layer's residual stream to read.
        bank: Optional shared :class:`SAEBank` (reuse it to avoid reloading SAEs).
        top_k: How many of the most active features to return.
        position: Sequence position (default ``-1`` = last token).
        fetch_labels: If True, look up human descriptions on Neuronpedia (needs
            network; degrades gracefully if offline).

    Returns:
        An :class:`SAEDecomposition` listing the most active concepts.
    """
    bank = bank or SAEBank(session)
    sae = bank.get(layer)

    _, cache = session.run_with_cache(prompt)
    acts = cache[_sae_id_for_layer(layer)]  # [1, seq, d_model]
    acts = acts.to(session.device)

    feature_acts = sae.encode(acts)  # [1, seq, d_sae]
    fa = feature_acts[0, position]  # [d_sae]
    top = fa.topk(top_k)

    str_tokens = session.model.to_str_tokens(prompt)
    features: list[Feature] = []
    for val, idx in zip(top.values, top.indices):
        i = int(idx)
        label = _fetch_neuronpedia_label(layer, i) if fetch_labels else None
        features.append(
            Feature(
                index=i,
                activation=float(val),
                label=label,
                neuronpedia_url=(
                    f"https://www.neuronpedia.org/gpt2-small/{layer}-{NEURONPEDIA_SET}/{i}"
                ),
            )
        )

    return SAEDecomposition(
        prompt=prompt,
        layer=layer,
        position=position,
        token=str_tokens[position],
        features=features,
    )
