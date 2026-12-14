#!/usr/bin/env python3
"""Experiment — is the scope effect really about MLPs, or just about MLP0?

The threat to the headline
--------------------------
Part A reports that a circuit's measured sufficiency collapses when MLPs become
ablatable, and concludes that head-only sufficiency scores are an artifact of
what the experimenter declined to remove. There is a much narrower explanation
that would fit the same data.

In GPT-2, ``MLP0`` behaves less like a computational step and more like an
extension of the token embedding: it is widely treated as part of the input
representation rather than part of the circuit, and some published analyses
exclude it from ablation for exactly that reason. If ablating MLP0 is
effectively corrupting the embedding, then "sufficiency collapses when MLPs are
ablatable" would reduce to "sufficiency collapses when you destroy the input" —
true, but not a finding about circuit evaluation, and not a criticism of
head-only practice.

The Part B search run made this concrete: top-k by *exact* patching ranked
``L0MLP`` first and reached 0.74 sufficiency, while attribution-seeded methods
that never selected it stayed near 0.01.

The test
--------
Decompose the ablation scope into four variants and score the same circuits
under each:

    heads_only          no MLP is ablatable                (prior work)
    heads_mlp0_only     only MLP0 is ablatable
    heads_no_mlp0       every MLP except MLP0 is ablatable
    heads_and_mlps      every MLP is ablatable              (our default)

If the collapse is entirely MLP0, ``heads_no_mlp0`` will look like
``heads_only`` and the headline needs rewriting to a narrower claim. If the
collapse survives without MLP0, the finding is about MLPs as computation and
stands as stated.

Outputs (to runs/scope_decomposition/):
    decomposition.json — every circuit under every scope variant

Run it:
    python scripts/exp_scope_decomposition.py --quick
    python scripts/exp_scope_decomposition.py --tasks ioi greater_than acronym
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from glassbox.analysis.components import all_components, head, mlp  # noqa: E402
from glassbox.analysis.faithfulness import _bootstrap_ci, _faithfulness_chunk  # noqa: E402
from glassbox.analysis.search import eap_head_ranking  # noqa: E402
from glassbox.analysis.determinism import check_gradient_determinism  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS, generate_pairs, get_task, screen_task  # noqa: E402

# Which MLPs are ablatable under each variant, given the model's layer count.
SCOPE_VARIANTS = {
    "heads_only": lambda n: set(),
    "heads_mlp0_only": lambda n: {0},
    "heads_no_mlp0": lambda n: set(range(1, n)),
    "heads_and_mlps": lambda n: set(range(n)),
}


def score_under_scope(
    session: Session, pairs, circuit, ablatable_mlps: set[int],
    *, metric: str = "logit_diff", ablation: str = "patch", batch_size: int = 16,
) -> tuple[float, float, tuple[float, float]]:
    """Sufficiency/necessity with an arbitrary subset of MLPs ablatable.

    ``batch_circuit_faithfulness`` exposes scope as a boolean, which cannot
    express "all MLPs except MLP0". This builds the universe explicitly and
    reuses the same per-chunk machinery, so the numbers are directly comparable
    to the grid's rather than being a parallel implementation.
    """
    model = session.model
    n_layers = model.cfg.n_layers
    universe = {head(l, h) for l in range(n_layers) for h in range(model.cfg.n_heads)}
    universe |= {mlp(l) for l in sorted(ablatable_mlps)}
    circuit_set = set(circuit)
    complement = universe - circuit_set
    include_mlps = bool(ablatable_mlps)

    groups: dict[int, list] = {}
    for p in pairs:
        groups.setdefault(model.to_tokens(p.clean).shape[1], []).append(p)

    suff: list[float] = []
    nec: list[float] = []
    for _, group in sorted(groups.items()):
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            s, n = _faithfulness_chunk(
                session, chunk, circuit_set, complement, universe,
                metric, ablation, include_mlps, 4, 0,
            )
            suff += s
            nec += n
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    return mean(suff), mean(nec), _bootstrap_ci(suff)


def circuits_for(session: Session, task_name: str, pairs) -> dict[str, list]:
    out: dict[str, list] = {
        "eap_ig_top8": eap_head_ranking(session, pairs, include_mlps=True)[:8]
    }
    ref = get_task(task_name).reference_circuit(session.model_name)
    if ref:
        out["literature"] = ref
        if task_name == "ioi":
            out["name_movers"] = [head(9, 9), head(9, 6), head(10, 0)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="gpt2-small")
    ap.add_argument("--tasks", nargs="+", default=["ioi"], choices=list(TASKS))
    ap.add_argument("--n-pairs", type=int, default=64)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cpu",
                    help="torch device (CPU is the default for the gradient-based circuit ranking)")
    ap.add_argument("--out", default="runs/scope_decomposition")
    args = ap.parse_args()
    if args.quick:
        args.n_pairs = 16

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...", flush=True)
    session = Session.load(args.model, device=args.device)
    check_gradient_determinism(session, strict=True)
    n_layers = session.cfg.n_layers
    rows: list[dict] = []

    for task_name in args.tasks:
        print(f"\n{'=' * 82}\n=== {task_name} ===\n{'=' * 82}", flush=True)
        pairs = generate_pairs(session, task_name, args.n_pairs, seed=0)
        v = screen_task(session, pairs, task_name=task_name)
        print(v.summary(), flush=True)
        if not v.usable:
            continue

        circuits = circuits_for(session, task_name, pairs)
        print(f"\n{'circuit':<15}" + "".join(f"{k:>18}" for k in SCOPE_VARIANTS))
        print("-" * 82)
        for circuit_name, circuit in circuits.items():
            cells = {}
            for variant, chooser in SCOPE_VARIANTS.items():
                s, n, ci = score_under_scope(session, pairs, circuit, chooser(n_layers))
                cells[variant] = s
                rows.append({
                    "task": task_name, "circuit": circuit_name, "variant": variant,
                    "sufficiency": s, "necessity": n, "sufficiency_ci": list(ci),
                })
            print(f"{circuit_name:<15}" + "".join(f"{cells[k]:>18.3f}" for k in SCOPE_VARIANTS),
                  flush=True)
        (out_dir / "decomposition.json").write_text(json.dumps({"rows": rows}, indent=2))

    verdict(rows)
    print(f"\nWrote {out_dir / 'decomposition.json'}")


def verdict(rows: list[dict]) -> None:
    """State plainly whether the headline survives without MLP0."""
    if not rows:
        return
    print(f"\n{'=' * 82}\nIS THE SCOPE EFFECT JUST MLP0?\n{'=' * 82}")
    print(f"{'task':<14}{'circuit':<15}{'drop from MLP0':>17}"
          f"{'drop from others':>19}{'verdict':>14}")
    print("-" * 82)
    survives = 0
    total = 0
    for task in sorted({r["task"] for r in rows}):
        for circuit in sorted({r["circuit"] for r in rows if r["task"] == task}):
            g = {r["variant"]: r["sufficiency"] for r in rows
                 if r["task"] == task and r["circuit"] == circuit}
            if len(g) < 4:
                continue
            base = g["heads_only"]
            mlp0_drop = base - g["heads_mlp0_only"]
            others_drop = base - g["heads_no_mlp0"]
            total += 1
            # "Survives" = removing every MLP *except* MLP0 still costs a
            # substantial share of what removing all of them costs.
            full_drop = base - g["heads_and_mlps"]
            share = others_drop / full_drop if abs(full_drop) > 1e-6 else float("nan")
            ok = share == share and share > 0.3
            survives += bool(ok)
            print(f"{task:<14}{circuit:<15}{mlp0_drop:>17.3f}{others_drop:>19.3f}"
                  f"{'survives' if ok else 'MLP0-driven':>14}")
    print("-" * 82)
    print(f"  {survives}/{total} circuits keep a substantial scope effect with MLP0 excluded.")
    if total and survives < total / 2:
        print("  => The headline must be narrowed: the collapse is largely MLP0, which")
        print("     acts as an extended embedding rather than as circuit computation.")
    else:
        print("  => The finding is about MLPs as computation, not about MLP0 alone.")
    print("=" * 82)


if __name__ == "__main__":
    main()
