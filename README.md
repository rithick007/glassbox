# Glass Box

Glass Box is a local workbench for investigating how small transformer language models make a prediction. Inspect what the model computes, change an internal activation, and measure what happens to the prediction. The project pairs an interactive lab with a reproducible study of how ablation scope changes circuit-faithfulness scores.

Built by Rithick Bharathwaj S and Rohit Kesav Jegadeesan for the Computer Science and Engineering capstone at Chennai Institute of Technology.

## Try the workbench

Use Python 3.13, [uv](https://docs.astral.sh/uv/), and Node.js 22.12 or later. Run these commands from the repository root.

```bash
uv sync --locked --python 3.13 --extra api
uv run --locked --extra api uvicorn glassbox.api.app:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). The first request downloads GPT-2 small weights from Hugging Face (roughly 500 MB). The model is cached locally. The Concepts and Steering panels download a pretrained sparse autoencoder when requested.

1. Open **Predict** and run the default name-copying prompt. The model chooses who received an object.
2. Open **Patching** and compare a clean prompt with a corrupted version. Swap internal activations to see which locations recover the clean prediction.
3. Open **Faithfulness** and score the default three-head circuit. Run once with **heads only** and again with **heads + MLPs**, keeping the task, prompts, metric, and ablation method fixed.

The workbench also includes attention maps, a layer-by-layer logit lens, ablation, token attribution, feature steering, and circuit search. The shared web circuit editor accepts attention heads. The Python engine handles both attention heads and MLPs and also runs experiments on Pythia-160M. For an alternate API port and optional agent setup, see the [frontend guide](frontend/README.md).

## Research result

A circuit's **sufficiency** measures how much of a model behavior survives when only that circuit remains within the chosen ablation scope. **Necessity** measures how much the behavior changes when the circuit itself is removed. In the heads-only scope, every MLP continues to run while other attention heads are ablated.

| GPT-2 small circuit | Heads only | Heads + MLPs |
| --- | ---: | ---: |
| Name copying, three name-mover heads | 1.071 | 0.012 |
| Name copying, published IOI circuit | 0.828 | 0.095 |
| Greater-than comparison, published circuit | 0.796 | 0.004 |
| Acronym completion, EAP-IG top eight | 0.831 | 0.387 |

These are saved results for 64 canonical prompt pairs per configuration, using corrupt patching and a logit difference. With that protocol, all 24 matched GPT-2 comparisons moved by more than 0.2 when scope changed. Twenty scores fell and four already-negative scores moved toward zero. Across the full 576-cell GPT-2 grid, 217 normalized sufficiency scores fell outside the unit interval. In the Pythia-160M comparisons, widening scope lowered sufficiency in all 12 matched cases, with a median change of 0.134. [Research overview](RESEARCH.md) · [Technical report](Docs/TECHNICAL_REPORT.md)

The [circuit-search results](outputs/circuit_search/search.json) come from a CPU run, with 34 significant wins, four losses and 24 inconclusive comparisons after correction. The [agent evaluation](Docs/evidence/partc-pilot-2026-08-04.md) is a single-task pilot. The [MIB graph exports](outputs/mib_submission) have been checked for format and await scoring in the official evaluator. The study covers controlled tasks on two small models.

## Reproduce the saved analysis

Verify the artifacts and replay the main analysis without downloading model weights.

```bash
shasum -a 256 -c outputs/MANIFEST.sha256
uv run --locked python scripts/analyse_grid.py
uv run --locked python paper/make_tables.py
```

The [technical report](Docs/TECHNICAL_REPORT.md) documents the experiment protocols and the [reference](Docs/GLASS_BOX_COMPLETE.md) maps them to the code. To run a small fresh experiment on CPU:

```bash
uv run --locked python scripts/exp_faithfulness_grid.py --quick --device cpu
```

New experiment runs write to `runs/` by default. The checked-in evidence lives in `outputs/`. Use [requirements-lock.txt](requirements-lock.txt) for the archived experiment pins and `uv.lock` for the current app. Use CPU for reportable gradient-based experiments. On Apple MPS, gradient rankings were observed to vary between fresh processes. [Reproducibility notes](RESEARCH.md)

## Run the checks

```bash
uv sync --locked --extra api --extra agent --extra dev
uv run --locked --extra api --extra agent --extra dev pytest
cd frontend
npm ci
npm run lint
npm run build
```

The test suite uses no provider keys and requires no model downloads. The optional LangGraph agent makes external model-provider calls when you start a run with a configured key. Keep the API bound to loopback for local use. The current service shares one model session and trusts its local callers.
