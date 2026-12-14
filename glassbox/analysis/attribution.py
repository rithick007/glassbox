"""\"Why did you say that?\" — attribute one prediction to the parts responsible.

This module answers the question a user most wants to ask: the model said
" Mary" — *why*? It combines two complementary views:

1. **Direct Logit Attribution (DLA).** The logit of the predicted token is, to a
   very good approximation, a sum of contributions written by each component
   (every attention head and every MLP) into the residual stream and read out by
   the unembedding. DLA splits that sum back up, so we can say "head L9H9
   contributed +2.1 to the ' Mary' logit, MLP9 contributed +0.4, ...". This is
   *exact* arithmetic about the final read-out (modulo the final LayerNorm),
   which makes it a trustworthy backbone for the explanation.

2. **SAE concepts.** DLA tells you *which components*; SAEs tell you *which
   human concepts* were active when the decision was made. Together they turn
   "head 9.9 fired" into "the name-mover head copied the indirect-object name,
   while the residual stream carried the 'person name' concept."

DLA is observational, so for the headline component we can optionally confirm it
causally with the patching / faithfulness tools — the same triage-then-confirm
discipline used elsewhere in Glass Box.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from glassbox.session import Session


@dataclass
class Contribution:
    """One component's signed contribution to the predicted token's logit."""

    label: str  # e.g. "L9H9" or "MLP9" or "embed"
    value: float


@dataclass
class TokenExplanation:
    prompt: str
    predicted_token: str
    predicted_prob: float
    contributions: list[Contribution]  # sorted, most positive first
    concepts: list[str] = field(default_factory=list)  # optional SAE labels

    def as_text(self) -> str:
        lines = [
            f"Prompt    : {self.prompt!r}",
            f"Prediction: {self.predicted_token!r}  (p={self.predicted_prob*100:.1f}%)",
            "",
            "Top components pushing FOR this token (direct logit attribution):",
        ]
        for c in self.contributions:
            if c.value <= 0:
                continue
            lines.append(f"   {c.label:<8} {c.value:+.3f}")
        against = [c for c in self.contributions if c.value < 0][:3]
        if against:
            lines.append("Top components pushing AGAINST it:")
            for c in against:
                lines.append(f"   {c.label:<8} {c.value:+.3f}")
        if self.concepts:
            lines.append("")
            lines.append("Concepts active in the late residual stream (SAE):")
            for c in self.concepts:
                lines.append(f"   - {c}")
        return "\n".join(lines)


@torch.no_grad()
def explain_token(
    session: Session,
    prompt: str,
    *,
    token: str | None = None,
    top_k: int = 8,
    concept_layer: int | None = None,
    bank=None,
) -> TokenExplanation:
    """Explain the model's next-token prediction for ``prompt``.

    Args:
        token: The token to explain (e.g. ``" Mary"``). Defaults to the model's
            own top prediction.
        top_k: How many component contributions to report.
        concept_layer: If given, also list the top SAE feature labels at that
            layer's residual stream (needs ``sae_lens`` + network for labels).
        bank: Optional shared :class:`~glassbox.analysis.sae.SAEBank`.
    """
    model = session.model
    logits, cache = session.run_with_cache(prompt)
    final_logits = logits[0, -1]
    probs = final_logits.softmax(-1)

    if token is None:
        token_id = int(final_logits.argmax())
        token_str = session.str_token(token_id)
    else:
        token_id = session.to_single_token(token)
        token_str = token
    predicted_prob = float(probs[token_id])

    # The direction in residual space that, when read out, increases this logit.
    logit_direction = model.W_U[:, token_id]  # [d_model]

    # Per-head contributions at the final position: [n_components, batch, d_model].
    head_stack, head_labels = cache.stack_head_results(
        layer=-1, pos_slice=-1, return_labels=True
    )
    # Per-MLP-layer contributions at the final position.
    mlp_list = [cache["mlp_out", l][:, -1] for l in range(model.cfg.n_layers)]
    mlp_stack = torch.stack(mlp_list, dim=0)  # [n_layers, batch, d_model]
    mlp_labels = [f"MLP{l}" for l in range(model.cfg.n_layers)]

    full_stack = torch.cat([head_stack, mlp_stack], dim=0)
    labels = list(head_labels) + mlp_labels

    # Apply the final LayerNorm the same way the real read-out does, then project.
    scaled = cache.apply_ln_to_stack(full_stack, layer=-1, pos_slice=-1)
    if scaled.ndim == 3:  # [n_components, batch, d_model] -> drop batch
        scaled = scaled[:, 0, :]
    contrib_values = scaled @ logit_direction  # [n_components]

    contributions = [
        Contribution(label=_clean_label(lbl), value=float(v))
        for lbl, v in zip(labels, contrib_values)
    ]
    contributions.sort(key=lambda c: c.value, reverse=True)
    contributions = contributions[:top_k] + contributions[-3:]

    concepts: list[str] = []
    if concept_layer is not None:
        from glassbox.analysis.sae import decompose

        d = decompose(
            session, prompt, concept_layer, bank=bank, top_k=5, fetch_labels=True
        )
        concepts = [f.label or f"feature #{f.index}" for f in d.features]

    return TokenExplanation(
        prompt=prompt,
        predicted_token=token_str,
        predicted_prob=predicted_prob,
        contributions=contributions,
        concepts=concepts,
    )


def _clean_label(label: str) -> str:
    """Turn TransformerLens labels like 'L9H9' or '9_mlp_out' into tidy tags."""
    return label.replace("_mlp_out", "→MLP").strip()
