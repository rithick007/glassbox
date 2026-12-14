#!/usr/bin/env python3
"""Experiment — *what* are the MLPs doing that the scope effect measures?

The scope result (Part A) is a measurement claim: including MLPs in the
ablatable set moves the faithfulness verdict from 1.071 to 0.012. The obvious
follow-up question, and the first one a reviewer asks, is mechanistic: fine,
but what are those MLPs *for*? A paper that shows an effect without any account
of its source is easy to dismiss as an artifact of the harness.

This runner answers it three ways, each cheap and each attacking a different
alternative explanation.

1. **Direct logit attribution.** How much of the answer's logit do the MLPs
   write *directly* into the residual stream at the final position? If the
   answer is "almost none", their contribution is indirect -- they support the
   heads rather than writing the answer -- which is a substantive claim about
   the division of labour and not what most readers assume.

2. **Per-MLP necessity.** Ablate each MLP alone and measure the damage. This
   distinguishes "one critical MLP" from "diffuse contribution across twelve",
   and the answer decides whether a circuit could ever be repaired by adding a
   couple of MLPs to it.

3. **Cumulative restoration.** Add MLPs to the circuit in descending order of
   individual necessity and watch sufficiency recover. If a handful restores
   most of it, the practical recommendation is "name your MLPs"; if it takes
   nearly all twelve, the recommendation is "your head-only circuit was never
   a complete explanation".

Forward-only throughout, so it runs correctly on any backend (see
analysis/determinism.py for why that distinction matters here).

    python scripts/exp_mlp_mechanism.py --n-pairs 64
    # -> runs/mlp_mechanism/mechanism.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from glassbox.analysis.components import head, label, mlp  # noqa: E402
from glassbox.analysis.faithfulness import batch_circuit_faithfulness  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS, get_task  # noqa: E402

# The circuit the whole paper is about: Wang et al.'s name movers.
NAME_MOVERS = [head(9, 9), head(9, 6), head(10, 0)]


def direct_logit_share(session: Session, pairs, top_n: int = 5) -> dict:
    """What fraction of the answer's logit do MLPs write directly?

    Decomposes the final residual stream into per-component contributions and
    projects each onto the (correct - wrong) logit direction. This is direct
    logit attribution: it measures only what a component writes into the stream
    at the final position, not what it enables downstream.

    The distinction is the point. A component can be causally essential and
    contribute ~0 directly, by preparing information some later head moves.
    """
    model = session.model
    head_total = 0.0
    mlp_total = 0.0
    per_mlp: dict[str, float] = {}

    for pair in pairs:
        tokens = model.to_tokens(pair.clean)
        _, cache = model.run_with_cache(tokens)
        c_id = model.to_single_token(pair.correct)
        w_id = model.to_single_token(pair.wrong)
        # The direction in residual space that separates the two answers.
        direction = model.W_U[:, c_id] - model.W_U[:, w_id]

        # stack_head_results/decompose gives every head and MLP's write,
        # already layer-normalised the same way the unembedding sees it.
        per_head = cache.stack_head_results(layer=-1, pos_slice=-1)
        per_head = cache.apply_ln_to_stack(per_head, layer=-1, pos_slice=-1)
        head_dla = (per_head[:, 0, :] @ direction).detach()
        head_total += float(head_dla.sum())

        for layer in range(model.cfg.n_layers):
            out = cache[f"blocks.{layer}.hook_mlp_out"][0, -1]
            out = cache.apply_ln_to_stack(
                out.unsqueeze(0).unsqueeze(0), layer=-1, pos_slice=-1
            )[0, 0]
            v = float(out @ direction)
            mlp_total += v
            key = label(mlp(layer))
            per_mlp[key] = per_mlp.get(key, 0.0) + v

    n = len(pairs)
    total = abs(head_total) + abs(mlp_total)
    ranked = sorted(per_mlp.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return {
        "heads_direct_mean": head_total / n,
        "mlps_direct_mean": mlp_total / n,
        # Share of *magnitude*, not of signed sum: negative name movers mean the
        # signed totals partially cancel, and a share computed off a cancelled
        # sum is meaningless.
        "mlp_share_of_direct": (abs(mlp_total) / total) if total else float("nan"),
        "top_mlps_direct": [(k, v / n) for k, v in ranked[:top_n]],
    }


def per_mlp_necessity(session: Session, pairs, metric: str, ablation: str) -> list[dict]:
    """Damage from ablating each MLP alone, ranked."""
    rows = []
    for layer in range(session.model.cfg.n_layers):
        r = batch_circuit_faithfulness(
            session, pairs, [mlp(layer)],
            metric=metric, ablation=ablation, include_mlps=True,
        )
        rows.append({
            "mlp": label(mlp(layer)),
            "layer": layer,
            "necessity": r.necessity,
            "necessity_ci": list(r.necessity_ci),
        })
    return sorted(rows, key=lambda d: d["necessity"], reverse=True)


def cumulative_restoration(
    session: Session, pairs, order: list[int], metric: str, ablation: str
) -> list[dict]:
    """Add MLPs to the name-mover circuit one at a time; watch sufficiency."""
    points = []
    for k in range(len(order) + 1):
        circuit = NAME_MOVERS + [mlp(layer) for layer in order[:k]]
        r = batch_circuit_faithfulness(
            session, pairs, circuit,
            metric=metric, ablation=ablation, include_mlps=True,
        )
        points.append({
            "n_mlps_added": k,
            "added": [label(mlp(layer)) for layer in order[:k]],
            "sufficiency": r.sufficiency,
            "sufficiency_ci": list(r.sufficiency_ci),
        })
        print(f"  +{k:2d} MLPs -> sufficiency {r.sufficiency:+.3f}", flush=True)
    return points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--task", default="ioi", choices=list(TASKS))
    ap.add_argument("--n-pairs", type=int, default=64)
    ap.add_argument("--metric", default="logit_diff")
    ap.add_argument("--ablation", default="patch")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/mlp_mechanism")
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} on {args.device} ...", flush=True)
    session = Session.load(args.model, device=args.device)
    task = get_task(args.task)
    pairs = task.generate(session, n=args.n_pairs, seed=0)

    print("\n[1/3] Direct logit attribution — what do MLPs write directly?",
          flush=True)
    with torch.no_grad():
        direct = direct_logit_share(session, pairs[: min(16, len(pairs))])
    print(f"  heads direct  {direct['heads_direct_mean']:+.3f}", flush=True)
    print(f"  MLPs  direct  {direct['mlps_direct_mean']:+.3f}", flush=True)
    print(f"  MLP share of direct effect: {direct['mlp_share_of_direct']:.1%}",
          flush=True)

    print("\n[2/3] Per-MLP necessity — one critical MLP, or twelve small ones?",
          flush=True)
    necessity = per_mlp_necessity(session, pairs, args.metric, args.ablation)
    for row in necessity[:5]:
        lo, hi = row["necessity_ci"]
        print(f"  {row['mlp']:<8} necessity {row['necessity']:+.3f} "
              f"[{lo:+.2f},{hi:+.2f}]", flush=True)

    print("\n[3/3] Cumulative restoration — how many MLPs buy back the score?",
          flush=True)
    order = [row["layer"] for row in necessity]
    restoration = cumulative_restoration(
        session, pairs, order, args.metric, args.ablation
    )

    # The headline number: MLPs needed to recover 90% of the heads-only score.
    heads_only = batch_circuit_faithfulness(
        session, pairs, NAME_MOVERS,
        metric=args.metric, ablation=args.ablation, include_mlps=False,
    )
    target = 0.9 * heads_only.sufficiency
    needed = next(
        (p["n_mlps_added"] for p in restoration if p["sufficiency"] >= target),
        None,
    )

    result = {
        "model": args.model,
        "task": args.task,
        "metric": args.metric,
        "ablation": args.ablation,
        "n_pairs": len(pairs),
        "circuit": [label(c) for c in NAME_MOVERS],
        "heads_only_sufficiency": heads_only.sufficiency,
        "direct_logit_attribution": direct,
        "per_mlp_necessity": necessity,
        "cumulative_restoration": restoration,
        "mlps_to_recover_90pct": needed,
    }
    path = out_dir / "mechanism.json"
    path.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 70)
    print("MLP MECHANISM SUMMARY")
    print("=" * 70)
    print(f"  heads-only sufficiency:        {heads_only.sufficiency:+.3f}")
    print(f"  MLP share of direct logit:     {direct['mlp_share_of_direct']:.1%}")
    print(f"  most necessary single MLP:     {necessity[0]['mlp']} "
          f"({necessity[0]['necessity']:+.3f})")
    print(f"  MLPs to recover 90% of score:  {needed}")
    print("=" * 70)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
