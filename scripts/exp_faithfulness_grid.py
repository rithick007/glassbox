#!/usr/bin/env python3
"""Experiment — the circuit-faithfulness stress test (Paper 1, Part A).

One circuit, one behaviour — but every defensible way of *evaluating* it:

    scope     ∈ {heads_only, heads_and_mlps}
    metric    ∈ {logit_diff, prob_diff, kl}
    ablation  ∈ {patch, zero, mean, resample}
    prompts   ∈ {canonical, paraphrase} × {corruption A, corruption B}
    task      ∈ {ioi, greater_than, acronym}
    model     ∈ {gpt2-small, pythia-160m}

Holding the other choices fixed isolates **ablation scope**, the components
eligible for intervention outside the retained circuit. In the saved GPT-2
small grid, the canonical IOI name-mover circuit scores 1.071 when only heads
are ablatable and 0.012 when MLPs are also ablatable.

This runner emits the grid, then decomposes the variance in the verdict across
the axes (``analysis/stats.py``) so the claim is a number rather than an
impression.

Outputs (to runs/faithfulness_grid/):
    grid.json            every cell: sufficiency/necessity, CIs, n, viability
    variance.json        variance decomposition per response
    grid_<model>_<task>_<circuit>.png   metric x ablation heatmaps
    scope_effect.png     the headline figure

Run it:
    python scripts/exp_faithfulness_grid.py --quick        # smoke run
    python scripts/exp_faithfulness_grid.py --n-pairs 64   # paper numbers
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from glassbox.analysis.faithfulness import ABLATIONS, METRICS, batch_circuit_faithfulness  # noqa: E402
from glassbox.analysis.search import eap_head_ranking  # noqa: E402
from glassbox.analysis.stats import conditional_effect, variance_decomposition  # noqa: E402
from glassbox.analysis.determinism import check_gradient_determinism  # noqa: E402
from glassbox.session import Session  # noqa: E402
from glassbox.tasks import TASKS, get_task, screen_task  # noqa: E402

SCOPES = {"heads_only": False, "heads_and_mlps": True}

FACTORS = ["scope", "metric", "ablation", "template_set", "corruption", "circuit", "task", "model"]


def circuits_for(session: Session, task_name: str, pairs) -> dict[str, list]:
    """The circuits we stress-test for this task/model.

    Always includes an attribution-discovered circuit so every task has one,
    plus the literature's circuit where one exists. For ``acronym`` no
    published head-level circuit is transcribable, so only the discovered
    circuit is scored — which is stated rather than papered over.
    """
    ranking = eap_head_ranking(session, pairs, include_mlps=True)
    out: dict[str, list] = {"eap_ig_top8": ranking[:8]}
    reference = get_task(task_name).reference_circuit(session.model_name)
    if reference:
        out["literature"] = reference
        if task_name == "ioi":
            out["name_movers"] = [("head", 9, 9), ("head", 9, 6), ("head", 10, 0)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["gpt2-small", "pythia-160m"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--n-pairs", type=int, default=64)
    ap.add_argument("--quick", action="store_true",
                    help="8 pairs, gpt2-small, ioi only — smoke run")
    ap.add_argument("--device", default="cpu",
                    help="torch device (gradient-based; CPU is the default because MPS backward passes are not reproducible across processes)")
    ap.add_argument("--out", default="runs/faithfulness_grid")
    args = ap.parse_args()
    if args.quick:
        args.models, args.tasks, args.n_pairs = ["gpt2-small"], ["ioi"], 8

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {"n_pairs": args.n_pairs, "cells": [], "viability": []}

    for model_name in args.models:
        print(f"\n{'=' * 70}\n=== {model_name} ===\n{'=' * 70}")
        session = Session.load(model_name, device=args.device)
        check_gradient_determinism(session, strict=True)

        for task_name in args.tasks:
            task = get_task(task_name)
            print(f"\n--- task: {task_name} ---")

            prompt_sets = {}
            for tset in task.template_sets:
                for corr in task.corruptions:
                    try:
                        prompt_sets[(tset, corr)] = task.generate(
                            session, args.n_pairs, template_set=tset,
                            corruption=corr, seed=0,
                        )
                    except (ValueError, RuntimeError) as e:
                        print(f"  skipping {tset}/{corr}: {e}")

            if not prompt_sets:
                print(f"  no usable prompt sets for {task_name} on {model_name}")
                continue

            # Viability first: a faithfulness score on a behaviour the model
            # does not exhibit is meaningless, so it is reported before any
            # circuit is scored, and an unusable task is skipped loudly.
            usable = True
            for key, pairs in prompt_sets.items():
                v = screen_task(session, pairs, task_name=f"{task_name}/{key[1]}")
                print("  " + v.summary().replace("\n", "\n  "), flush=True)
                results["viability"].append({**v.as_dict(), "template_set": key[0],
                                             "corruption": key[1]})
                if not v.usable:
                    usable = False
            if not usable:
                print(f"  !! {task_name} is not usable on {model_name} — cells skipped")
                continue

            base_pairs = prompt_sets[(task.template_sets[0], task.corruptions[0])]
            circuits = circuits_for(session, task_name, base_pairs)
            print(f"  circuits: {', '.join(f'{k}({len(v)})' for k, v in circuits.items())}")

            for circuit_name, circuit in circuits.items():
                for (tset, corr), pairs in prompt_sets.items():
                    for scope_name, include_mlps in SCOPES.items():
                        for metric in METRICS:
                            for ablation in ABLATIONS:
                                t0 = time.time()
                                r = batch_circuit_faithfulness(
                                    session, pairs, circuit,
                                    metric=metric, ablation=ablation,
                                    include_mlps=include_mlps,
                                )
                                results["cells"].append({
                                    "model": model_name,
                                    "task": task_name,
                                    "circuit": circuit_name,
                                    "template_set": tset,
                                    "corruption": corr,
                                    "scope": scope_name,
                                    "metric": metric,
                                    "ablation": ablation,
                                    "n": r.n_pairs,
                                    "sufficiency": r.sufficiency,
                                    "sufficiency_ci": list(r.sufficiency_ci),
                                    "necessity": r.necessity,
                                    "necessity_ci": list(r.necessity_ci),
                                })
                                print(
                                    f"    {circuit_name:14s} {tset[:4]}/{corr[:4]:5s} "
                                    f"{scope_name:14s} {metric:10s}/{ablation:8s} "
                                    f"suff={r.sufficiency:+.2f} nec={r.necessity:+.2f} "
                                    f"({time.time() - t0:.1f}s)",
                                    flush=True,
                                )

            # Checkpoint after every task. The full grid is an hours-long run on
            # a laptop, and losing all of it to a kill at 90% is the kind of
            # thing that quietly turns into "we reported the smoke run".
            (out_dir / "grid.json").write_text(json.dumps(results, indent=2))
            print(f"  checkpoint: {len(results['cells'])} cells written", flush=True)

        del session  # free the model before loading the next (8 GB budget)

    (out_dir / "grid.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_dir / 'grid.json'}")

    if results["cells"]:
        report: dict = {}
        for response in ("sufficiency", "necessity"):
            d = variance_decomposition(results["cells"], FACTORS, response=response)
            report[response] = d.as_dict()
            print("\n" + d.summary())

        # The headline effect lives in an interaction, so quote it where it
        # actually bites: under the protocol the literature uses.
        STANDARD = {"ablation": "patch", "metric": "logit_diff"}
        print(
            "\nConditional on the standard protocol "
            "(corrupt-patching, logit difference):"
        )
        report["conditional"] = {}
        for factor in ("scope", "circuit", "task"):
            eff = conditional_effect(results["cells"], factor, "sufficiency", given=STANDARD)
            if len(eff) < 2:
                continue
            report["conditional"][factor] = eff
            span = max(eff.values()) - min(eff.values())
            levels = "  ".join(f"{k}={v:+.3f}" for k, v in sorted(eff.items(), key=str))
            print(f"  sufficiency by {factor:<9} {levels}   (swing {span:.3f})")

        # Per circuit: the marginal scope effect averages over circuits whose
        # sufficiency is near zero under both scopes, which understates it.
        # The per-circuit numbers are what a reader should be shown.
        print("\n  scope effect per circuit (standard protocol):")
        report["scope_per_circuit"] = {}
        for task_name in sorted({c["task"] for c in results["cells"]}):
            for circuit_name in sorted(
                {c["circuit"] for c in results["cells"] if c["task"] == task_name}
            ):
                eff = conditional_effect(
                    results["cells"], "scope", "sufficiency",
                    given={**STANDARD, "task": task_name, "circuit": circuit_name},
                )
                if len(eff) < 2:
                    continue
                ho = eff.get("heads_only", float("nan"))
                hm = eff.get("heads_and_mlps", float("nan"))
                report["scope_per_circuit"][f"{task_name}/{circuit_name}"] = eff
                print(
                    f"    {task_name:14s} {circuit_name:14s} "
                    f"heads_only={ho:+.3f} -> heads+mlps={hm:+.3f}  "
                    f"(swing {abs(ho - hm):.3f})"
                )

        (out_dir / "variance.json").write_text(json.dumps(report, indent=2))
        make_figures(results["cells"], out_dir)


def make_figures(cells: list[dict], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # --- headline: the scope effect, per task x circuit ---
    keys = sorted({(c["model"], c["task"], c["circuit"]) for c in cells})
    if keys:
        fig, ax = plt.subplots(figsize=(max(7, len(keys) * 1.5), 4.5))
        labels, heads_only, both = [], [], []
        for model, task, circuit in keys:
            sel = [c for c in cells if (c["model"], c["task"], c["circuit"]) == (model, task, circuit)]
            def mean(scope):
                vals = [c["sufficiency"] for c in sel
                        if c["scope"] == scope and c["sufficiency"] == c["sufficiency"]]
                return sum(vals) / len(vals) if vals else float("nan")
            labels.append(f"{task}\n{circuit}")
            heads_only.append(mean("heads_only"))
            both.append(mean("heads_and_mlps"))
        x = range(len(labels))
        ax.bar([i - 0.2 for i in x], heads_only, width=0.4, label="heads only")
        ax.bar([i + 0.2 for i in x], both, width=0.4, label="heads + MLPs")
        ax.set_xticks(list(x), labels, fontsize=8)
        ax.set_ylabel("measured sufficiency")
        ax.set_title(
            "The same circuit, the same prompts — only the ablation scope differs"
        )
        ax.axhline(0, color="#666", lw=0.8)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        p = out_dir / "scope_effect.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f"  figure -> {p}")

    # --- metric x ablation heatmaps, per model/task/circuit/scope ---
    from glassbox.analysis.faithfulness import ABLATIONS as ABL, METRICS as MET

    combos = sorted({(c["model"], c["task"], c["circuit"], c["scope"]) for c in cells})
    for model, task, circuit, scope in combos:
        sel = [
            c for c in cells
            if (c["model"], c["task"], c["circuit"], c["scope"]) == (model, task, circuit, scope)
            and c["template_set"] == sorted({x["template_set"] for x in cells})[0]
        ]
        if not sel:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for axis, key in zip(axes, ("sufficiency", "necessity")):
            grid = [
                [next((c[key] for c in sel if c["metric"] == m and c["ablation"] == a), float("nan"))
                 for a in ABL]
                for m in MET
            ]
            im = axis.imshow(grid, cmap="RdBu_r", vmin=-1.0, vmax=1.5)
            axis.set_xticks(range(len(ABL)), ABL, fontsize=8)
            axis.set_yticks(range(len(MET)), MET, fontsize=8)
            for i, row in enumerate(grid):
                for j, v in enumerate(row):
                    axis.text(j, i, "—" if v != v else f"{v:.2f}",
                              ha="center", va="center", fontsize=8)
            axis.set_title(f"{key} — {circuit}", fontsize=10)
            fig.colorbar(im, ax=axis, shrink=0.8)
        fig.suptitle(f"{model} · {task} · scope={scope}")
        fig.tight_layout()
        p = out_dir / f"grid_{model}_{task}_{circuit}_{scope}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
