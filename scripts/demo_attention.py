#!/usr/bin/env python3
"""Attention extraction — the observational view of what each head reads from.

Attention is one (deliberately non-headline) view in Glass Box: the weights show
what a head *looks at*, but they are not a faithful explanation of what the model
computes — that's why the causal tools (patching, ablation, attribution) carry
the real weight. Still, the heatmaps are intuitive and a good sanity check. This
script:

  1. verifies the environment by loading a small transformer via TransformerLens,
  2. prints the model's architecture so you can confirm the right model loaded,
  3. runs the model on toy prompts and extracts attention for every layer/head,
  4. prints sanity-check metrics (e.g. the strongest previous-token heads),
  5. saves heatmap images so you can see attention with your own eyes.

Usage:
    python scripts/demo_attention.py
    python scripts/demo_attention.py --model gpt2-small \\
        --prompt "The Eiffel Tower is in the city of"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make the project importable even without `pip install -e .`,
# by adding the repo root (parent of scripts/) to the import path.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")  # render to files; no display window needed
import matplotlib.pyplot as plt  # noqa: E402

from glassbox.model.attention import extract_attention, head_metrics  # noqa: E402
from glassbox.model.loader import load_model, model_summary  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "outputs" / "attention"

# A neutral sentence, plus the classic Indirect Object Identification (IOI)
# prompt — the IOI circuit is one of the project's validation targets.
TOY_PROMPTS = [
    "The cat sat on the mat.",
    "When Mary and John went to the store, John gave a drink to",
]


def plot_layer_heads(result, layer: int, out_path: Path) -> None:
    """Save a grid of heatmaps — one small panel per head — for a single layer."""
    n_heads = result.n_heads
    cols = 4
    rows = (n_heads + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
    axes = axes.flatten()
    for head in range(n_heads):
        ax = axes[head]
        ax.imshow(result.patterns[layer, head], cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"L{layer}H{head}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for unused in range(n_heads, len(axes)):
        axes[unused].axis("off")
    fig.suptitle(f"Attention patterns — layer {layer}\n{result.prompt!r}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_single_head(result, layer: int, head: int, out_path: Path) -> None:
    """Save one fully labelled heatmap for a specific (layer, head)."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(result.patterns[layer, head], cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(result.seq_len))
    ax.set_yticks(range(result.seq_len))
    ax.set_xticklabels(result.tokens, rotation=90, fontsize=7)
    ax.set_yticklabels(result.tokens, fontsize=7)
    ax.set_xlabel("key  (token being attended to)")
    ax.set_ylabel("query  (token doing the attending)")
    ax.set_title(f"Attention — layer {layer}, head {head}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Attention extraction demo.")
    parser.add_argument("--model", default="gpt2-small", help="Model to load.")
    parser.add_argument("--prompt", default=None, help="Custom prompt (optional).")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output directory.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model} ...")
    model = load_model(args.model)
    print("Model loaded. Configuration:")
    for key, value in model_summary(model).items():
        print(f"  {key:>10}: {value}")

    prompts = [args.prompt] if args.prompt else TOY_PROMPTS
    all_metrics: dict[str, list[dict]] = {}

    for index, prompt in enumerate(prompts):
        print(f"\n--- Prompt {index}: {prompt!r}")
        result = extract_attention(model, prompt)
        print(f"  tokens ({result.seq_len}): {result.tokens}")
        print(
            f"  attention tensor shape: {tuple(result.patterns.shape)} "
            "[n_layers, n_heads, seq, seq]"
        )

        metrics = head_metrics(result)
        all_metrics[prompt] = metrics

        # Rank heads by how strongly they attend to the previous token.
        top_prev = sorted(metrics, key=lambda m: m["prev_token"], reverse=True)[:5]
        print("  Strongest previous-token heads:")
        for m in top_prev:
            print(
                f"    L{m['layer']}H{m['head']}  "
                f"prev={m['prev_token']:.2f}  "
                f"first={m['first_token']:.2f}  self={m['self']:.2f}"
            )

        # Save visualizations for the first prompt only (keeps the run quick).
        if index == 0:
            grid_path = out_dir / "layer0_all_heads.png"
            plot_layer_heads(result, layer=0, out_path=grid_path)
            print(f"  saved {grid_path}")

            best = top_prev[0]
            head_path = (
                out_dir / f"best_prev_token_head_L{best['layer']}H{best['head']}.png"
            )
            plot_single_head(result, best["layer"], best["head"], head_path)
            print(f"  saved {head_path}")

    metrics_path = out_dir / "head_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    print(f"\nSaved per-head metrics to {metrics_path}")
    print("Attention extraction complete.")


if __name__ == "__main__":
    main()
