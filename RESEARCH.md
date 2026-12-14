# Glass Box research evidence

Glass Box tests how experimental choices affect circuit faithfulness in small
transformers. The focused manuscript studies **ablation scope**, the set of
components eligible for intervention. Miller et al. (2024) document different
granularities in prior work. The experiment here holds the circuit, prompt set,
metric and ablation method fixed while changing whether MLPs can be ablated.
[Technical report](Docs/TECHNICAL_REPORT.md) · [IEEE manuscript source](paper/paper_ieee.tex)

## A. Ablation scope

With 64 prompt pairs per cell, corrupt-patching and logit difference, the
canonical GPT-2 small prompt sets yield:

| Task | Circuit | Heads only | Heads + MLPs |
| --- | --- | ---: | ---: |
| Name copying (IOI) | Name-movers, 3 heads | 1.071 | 0.012 |
| Name copying (IOI) | Wang et al. reference heads | 0.828 | 0.095 |
| Greater-than | Hanna et al. reference circuit | 0.796 | 0.004 |
| Acronym completion | EAP-IG top 8 | 0.831 | 0.387 |

In the 576-cell GPT-2 grid, all 24 matched standard-protocol comparisons move
by more than 0.2. The median absolute change is **0.584** (range 0.205–1.292).
Twenty scores decrease. Four already-negative IOI/ABC scores move toward zero.
Across the whole grid, 167 of 576 scores are below zero and 50 are above one,
so 37.7% fall outside the usual reference interval. The variance decomposition
assigns 3.5% to scope as a main effect and 5.4% to scope × circuit. Ablation
method (12.7%) and corruption (12.6%) have larger main effects.
[GPT-2 grid](outputs/faithfulness_grid/grid.json) · [Variance](outputs/faithfulness_grid/variance.json)

With the three name-mover heads, holding MLP0 fixed still reduces
sufficiency from 1.071 to 0.565 when other MLPs become ablatable. Restoring
the MLPs to the circuit recovers the original score, with nine of twelve
needed to recover 90%. Direct logit attribution assigns the MLPs 12.2% of
the measured heads-plus-MLPs contribution to the logit difference. Together,
these observations support a distributed dependence on MLPs and are
consistent with indirect support of the head circuit.
[MLP0 control](outputs/scope_decomposition/decomposition.json) · [Restoration experiment](outputs/mlp_mechanism/mechanism.json)

Pythia-160M shows the predicted direction in **12 of 12** matched
comparisons across the same three tasks, with a smaller median scope effect
of 0.134 versus 0.427 for matched GPT-2 circuits. Comparisons match the
discovery method and experimental settings, and each model has its own
discovered circuit. Attention and MLP ordering is a candidate explanation
for the difference. The two-model comparison does not isolate architecture
from other differences between models.
[Pythia grid](outputs/faithfulness_grid_pythia/grid.json)

The edge experiment ranked 11,298 edges per task. MLPs touch 92–100% of the
top 25 edges, and the score changes when the node circuit induced by those
edges is evaluated under the two ablation scopes. This experiment measures
node faithfulness for edge-derived candidates.
[Edge analysis](outputs/edge_circuits/edges.json)

## B. Faithfulness-guided search

The CPU experiment compares greedy search seeded by EAP-IG with top-*k*
EAP-IG, top-*k* exact patching, and greedy search seeded by exact patching.
Circuit selection uses training prompts. The comparison uses the same
held-out prompts for each circuit and applies Holm–Bonferroni correction
across 62 paired tests. The measured result is **34 significant wins,
four losses, and 24 inconclusive comparisons**. Two losses are at IOI
size two and two at greater-than size four. At IOI size ten, greedy
sufficiency is 0.998 compared with 0.737 for top-*k* exact patching.
[Search paths and tests](outputs/circuit_search/search.json)

MLP rank agreement with exact patching is −0.04 for plain EAP on IOI.
With integrated gradients, the MLP rank correlations across the three tasks
are 0.72, 0.97, and 0.90. The early MPS search results are historical because
their gradient rankings varied across fresh processes on the benchmark setup.
Reportable gradient experiments default to CPU.
[Attribution benchmark](outputs/attribution_quality/quality.json) · [Backend guard](glassbox/analysis/determinism.py)

## C. Agent pilot

One paired-condition IOI pilot is documented. The blind condition submitted
24 components, measured none of them, and scored 0.056 sufficiency. The
grounded condition hit its step cap before submission, so the pilot gives no
estimate of the effect of measurement access. A larger run should report
completion and failure rates, held-out faithfulness, grounding, and compute
cost. Provider-backed runs send tool inputs and outputs to the selected
external provider.
[Recovered pilot record](Docs/evidence/partc-pilot-2026-08-04.md)

## Replay the released evidence

The files under `outputs/` are the saved measurements. The published JSON
encodes unavailable diagnostics as `null`. Verify file integrity and replay
the analysis from those measurements:

```bash
shasum -a 256 -c outputs/MANIFEST.sha256   # or sha256sum -c on Linux
python scripts/analyse_grid.py
python scripts/analyse_grid.py --grid outputs/faithfulness_grid_pythia/grid.json
python scripts/fig_scope_effect.py
python paper/make_tables.py
python paper/make_tables.py --wide
```

These commands read saved artifacts and regenerate the analysis, figure and
tables without model weights or model-provider calls. See the [setup
instructions](README.md) for dependencies. A full experiment replay also
requires the model weights and tokenizers. The historical environment is
recorded in `requirements-lock.txt`. Fresh experiment runs write into
`runs/` so the saved evidence stays intact.

```bash
python scripts/exp_faithfulness_grid.py --models gpt2-small --device cpu
python scripts/exp_faithfulness_grid.py --models pythia-160m --device cpu --out runs/faithfulness_grid_pythia
python scripts/exp_circuit_search.py --tasks ioi greater_than acronym --device cpu
```

The seeds and prompt generators live in [the task package](glassbox/tasks).
The July 2026 IOI review exports reproduce with the original ABB-only
generator and seed zero. The current generator also samples BAB prompts to
reduce first-name shortcuts. Use the current generator for fresh runs.
Task screening checks model accuracy, the
clean–corrupt margin, and answer-position shortcuts where applicable. The
greater-than experiment uses a two-token readout, so its raw scores are tied to
that setup.

The released model comparison covers two small base models and three
controlled tasks. The official MIB harness has not scored the exported
circuits. The manuscript is a project research draft.
