"""Components — what a circuit is actually made of.

Why this module exists
----------------------
The first version of this engine equated "circuit" with "set of attention
heads", because that is what the IOI reproduction needed. That is no longer
defensible: the circuit of Wang et al. (2022) contains MLPs, and a claim that
a set of heads is *sufficient* for a behaviour is trivially weakened if the
MLPs doing half the work were silently left un-ablated. A head-only sufficiency
score answers a question nobody asked.

So a circuit here is a set of **components**, each a node in the computational
graph that we can read and overwrite:

    ("head", layer, head_index)   -> blocks.{L}.attn.hook_z   [b, s, n_heads, d_head]
    ("mlp",  layer, -1)           -> blocks.{L}.hook_mlp_out  [b, s, d_model]

Everything downstream (faithfulness, search, the agent) speaks this type, and
legacy ``(layer, head)`` pairs are still accepted so existing scripts, the API
and the frontend keep working.

The other job of this module is the :class:`Ablator`, which owns the one piece
of logic every causal experiment shares: given a set of components and a way of
"removing" them, run the model with those components overwritten. Having it in
one place is what let two real bugs get fixed once instead of three times ---
see :func:`build_replacements`.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from transformer_lens.hook_points import HookPoint

# (kind, layer, index). MLPs use index -1 — they are not subdivided.
Component = tuple[str, int, int]

KINDS = ("head", "mlp")


def head(layer: int, index: int) -> Component:
    return ("head", int(layer), int(index))


def mlp(layer: int) -> Component:
    return ("mlp", int(layer), -1)


def parse_components(spec: Iterable) -> list[Component]:
    """Coerce the many shapes callers use into canonical components.

    Accepts, in order of how often they turn up:

    * ``(9, 9)`` / ``[9, 9]`` — a head, the legacy shape used by the API, the
      frontend and every existing script.
    * ``("head", 9, 9)`` / ``("mlp", 5, -1)`` — canonical triples.
    * ``("mlp", 5)`` — an MLP without the redundant index.

    Raises:
        ValueError: on an unknown kind or an unparseable entry.
    """
    out: list[Component] = []
    for item in spec:
        if isinstance(item, str):
            raise ValueError(f"expected a component, got the bare string {item!r}")
        parts = list(item)
        # A leading *kind* string is what distinguishes ("mlp", 5) from a head
        # pair. Numeric strings are not kinds — an LLM emitting ["9", "9"] means
        # a head, and rejecting that on a type technicality would fail a run for
        # a formatting slip rather than a substantive error.
        leading_kind = isinstance(parts[0], str) and parts[0] in KINDS
        if len(parts) == 2 and not leading_kind:
            out.append(head(int(parts[0]), int(parts[1])))
        elif len(parts) == 2 and parts[0] == "mlp":
            out.append(mlp(int(parts[1])))
        elif len(parts) == 3 and isinstance(parts[0], str):
            kind = parts[0]
            if kind not in KINDS:
                raise ValueError(f"unknown component kind {kind!r}, expected one of {KINDS}")
            out.append((kind, int(parts[1]), int(parts[2])))
        elif len(parts) == 2 and isinstance(parts[0], str):
            raise ValueError(f"unknown component kind {parts[0]!r}, expected one of {KINDS}")
        else:
            raise ValueError(
                f"cannot parse {item!r} as a component; use [layer, head] or "
                '["mlp", layer]'
            )
    return out


def label(c: Component) -> str:
    """Short display form: ``L9H9`` / ``L5MLP``."""
    kind, layer, index = c
    return f"L{layer}H{index}" if kind == "head" else f"L{layer}MLP"


def all_components(cfg, *, include_mlps: bool = True) -> set[Component]:
    """Every node in the model, i.e. the reference set for 'ablate everything'."""
    comps = {
        head(l, h) for l in range(cfg.n_layers) for h in range(cfg.n_heads)
    }
    if include_mlps:
        comps |= {mlp(l) for l in range(cfg.n_layers)}
    return comps


def validate(cfg, components: Sequence[Component]) -> None:
    """Reject out-of-range components with a message that says what is valid."""
    for kind, layer, index in components:
        if not 0 <= layer < cfg.n_layers:
            # Name the offending component, not just the number. Callers are
            # often passing a list of twenty, and "layer -1 out of range" with
            # no indication of which entry is a scavenger hunt.
            raise ValueError(
                f"layer {layer} out of range in {kind} component "
                f"{(kind, layer, index)}: valid layers are 0..{cfg.n_layers - 1}"
            )
        if kind == "head" and not 0 <= index < cfg.n_heads:
            raise ValueError(
                f"head {index} out of range in {(kind, layer, index)}: "
                f"valid heads are 0..{cfg.n_heads - 1}"
            )


def hook_name(c: Component) -> str:
    kind, layer, _ = c
    return (
        f"blocks.{layer}.attn.hook_z" if kind == "head" else f"blocks.{layer}.hook_mlp_out"
    )


def cache_filter(*, include_mlps: bool = True):
    """``names_filter`` for ``run_with_cache`` — only the tensors we can ablate."""
    if include_mlps:
        return lambda name: name.endswith("attn.hook_z") or name.endswith("hook_mlp_out")
    return lambda name: name.endswith("attn.hook_z")


# ---------------------------------------------------------------------------
# Ablation: how a component is "removed", and the replacement values that means
# ---------------------------------------------------------------------------

ABLATIONS = ("patch", "zero", "mean", "resample")


def build_replacements(
    corrupt_cache,
    cfg,
    ablation: str,
    *,
    include_mlps: bool = True,
    n_resamples: int = 4,
    seed: int = 0,
) -> dict[str, torch.Tensor | None]:
    """Per-hook replacement activations for one ablation method.

    Returns a mapping from hook name to the tensor to write in (or ``None``,
    meaning "write zeros"). Two subtleties here were previously wrong, and both
    change published-style numbers:

    **Mean ablation is per-position.** The obvious implementation averages the
    cached activations over batch *and* sequence position, which collapses an
    activation that varies systematically along the sequence into a single
    vector. For a task like IOI — where a head's job is defined relative to
    where the names sit — that destroys exactly the structure under study, and
    inflates the apparent damage of a "mean" ablation. The field's convention
    (Wang et al. 2022) is the mean over the corrupt *distribution* at each
    position, which is what we compute: mean over batch only, broadcast along
    the batch axis.

    **Resample ablation averages over several draws.** A single fixed
    permutation is one sample of an interchange intervention, and on the small
    batches this engine runs it is a noisy one — the verdict then partly
    reflects which neighbour each prompt happened to be paired with. We average
    the replacement over ``n_resamples`` distinct derangements, which is both
    lower-variance and deterministic given ``seed``.
    """
    if ablation not in ABLATIONS:
        raise ValueError(f"ablation must be one of {ABLATIONS}, got {ablation!r}")

    reps: dict[str, torch.Tensor | None] = {}
    layers = range(cfg.n_layers)
    kinds = ["head"] + (["mlp"] if include_mlps else [])

    for kind in kinds:
        for layer in layers:
            name = hook_name((kind, layer, 0))
            if name not in corrupt_cache:
                continue
            z = corrupt_cache[name]
            if ablation == "patch":
                reps[name] = z
            elif ablation == "zero":
                reps[name] = None  # the hook writes zeros
            elif ablation == "mean":
                # Mean over batch only — position structure is preserved.
                reps[name] = z.mean(dim=0, keepdim=True).expand_as(z)
            else:  # resample
                reps[name] = _mean_resample(z, n_resamples=n_resamples, seed=seed)
    return reps


def _mean_resample(z: torch.Tensor, *, n_resamples: int, seed: int) -> torch.Tensor:
    """Average of several derangements of the batch — a low-variance interchange.

    With a batch of 1 there is no other prompt to swap in, so resampling
    degenerates to patching; we return the tensor unchanged rather than
    pretending an intervention happened.
    """
    batch = z.shape[0]
    if batch < 2:
        return z
    g = torch.Generator().manual_seed(seed)
    acc = torch.zeros_like(z)
    draws = 0
    for k in range(n_resamples):
        # Random derangement via a random permutation rejected until no fixed
        # points; fall back to a cyclic shift, which is a derangement by
        # construction, so this always terminates.
        perm = None
        for _ in range(8):
            candidate = torch.randperm(batch, generator=g)
            if not bool((candidate == torch.arange(batch)).any()):
                perm = candidate
                break
        if perm is None:
            perm = torch.roll(torch.arange(batch), shifts=1 + (k % (batch - 1)))
        acc += z[perm]
        draws += 1
    return acc / draws


class Ablator:
    """Runs the model with a chosen set of components overwritten.

    Precomputes replacement activations once, then answers many
    "run with these components removed" queries with one forward pass each —
    which is what makes a search over hundreds of candidate circuits tractable
    on a laptop.
    """

    def __init__(
        self,
        model,
        tokens: torch.Tensor,
        replacements: dict[str, torch.Tensor | None],
    ) -> None:
        self.model = model
        self.tokens = tokens
        self.replacements = replacements

    def run(self, components: Iterable[Component]) -> torch.Tensor:
        """Forward pass with ``components`` replaced. Returns logits."""
        by_hook: dict[str, list[Component]] = {}
        for c in components:
            by_hook.setdefault(hook_name(c), []).append(c)

        fwd_hooks = [
            (name, self._make_hook(name, comps)) for name, comps in by_hook.items()
        ]
        with torch.no_grad():
            return self.model.run_with_hooks(self.tokens, fwd_hooks=fwd_hooks)

    def _make_hook(self, name: str, comps: list[Component]):
        replacement = self.replacements.get(name)
        kind = comps[0][0]
        indices = [c[2] for c in comps] if kind == "head" else None

        def hook(act: torch.Tensor, hook: HookPoint):
            if kind == "head":
                if replacement is None:
                    act[:, :, indices, :] = 0.0
                else:
                    act[:, :, indices, :] = replacement[:, :, indices, :]
            else:  # the whole MLP output at this layer
                if replacement is None:
                    act[:] = 0.0
                else:
                    act[:] = replacement
            return act

        return hook
