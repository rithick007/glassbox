# Glass Box — The Complete Reference

**Anatomy of a Thought: An Interactive Framework for Mechanistic Interpretability of Transformer Language Models**

This document is the single place to understand everything in this project: what
was built, what it found, what every file does, and where to learn each
underlying topic from scratch. It assumes no prior knowledge of
interpretability and links a video for every large idea.

Its companion, `UNDERSTANDING_GLASSBOX.md`, is the gentler conceptual tour.
This one is the reference: more detail, more code, more honesty about what is
and is not established.

---

# Part 0 — Final survey: what exists

## 0.1 Evidence available in the repository

The saved artifacts cover a 576-cell GPT-2 grid and a 288-cell Pythia grid,
circuit search, attribution and edge analysis, MLP0 decomposition, and MLP
restoration. [Research evidence and replay instructions](../RESEARCH.md)

## 0.2 Measured results

**The headline — ablation scope changes the verdict.** The canonical IOI
name-mover circuit (L9H9, L9H6, L10H0) scores **1.071** sufficiency when only
other attention heads may be ablated, and **0.012** when the MLPs may be
ablated too. Same circuit, same prompts, same metric, same corruption. All 24
standard-protocol configurations move by more than 0.2 (median 0.584, range
0.205–1.292).

**It survives the obvious objections.** Adding the MLPs to the *circuit*
restores the score exactly, so it is not an implementation artifact. Holding
MLP0 fixed — the "MLP0 is really the embedding" objection — still costs
0.155–0.505. It persists at the edge level, where MLPs touch 92–100% of the top
25 edges.

**Why it was missed.** As a main effect, scope explains only 3.5% of grid
variance, behind ablation method (12.7%), corruption (12.6%) and task (11.3%).
The effect lives in interactions and is concentrated in the exact protocol the
field uses, which a main-effects table under-weights.

**Circuit search works.** EAP-IG-seeded greedy search records **34 wins, 4 losses and 24 inconclusive
results** in paired, Holm–Bonferroni-corrected comparisons against top-*k* and
exact-patching-seeded search baselines. On IOI at k=10: 0.998 versus 0.737 for top-*k*-exact.

**Plain EAP ranks MLPs at chance.** On IOI, r = −0.04 against exact patching for
MLPs, while its aggregate correlation looks healthy at r = 0.16 — because the
aggregate is dominated by 144 heads. EAP-IG repairs it (r = 0.72–0.97).

**Sufficiency often is not a fraction.** 37.7% of the 576 grid values fall
outside [0,1] (29.0% below, 8.7% above).

**A reproducibility hazard, found the hard way.** Gradients on Apple's MPS
backend are not reproducible *across processes*. The MPS search run reported 19 wins and 16 losses. The CPU run reported
34 wins and 4 losses under the corrected comparison procedure.

## 0.3 What is pilot-stage or open

Stated plainly, because a capstone that overclaims is worse than one that
doesn't.

| Item | Status | Blocker |
|---|---|---|
| Part C (LLM agent) | Pilot, n=1 | The grounded condition hit its step cap |
| Pythia-160M | **Run** — direction 12/12, magnitude ~3x smaller | — |
| MLP mechanism | **Run** — MLPs write 12.2% directly, 9 of 12 needed for 90% | — |
| MIB benchmark | Export built and format-validated; **no score** | Needs their datasets + harness |
| Paper compilation | Done (tectonic) | — |

**Cross-model (new).** Pythia-160M reproduces the *direction* in all 12 matched
configurations but at roughly one-third the magnitude. GPT-2 runs attention and MLP in **series**, while Pythia runs them in
**parallel**. This difference is a candidate explanation for the smaller
median effect. Two models are insufficient to isolate its cause.

**MLP restoration.** Direct logit attribution assigns 12.2% of the combined
head and MLP contribution to MLPs. The restoration experiment needed nine of
twelve MLPs to recover 90% of the score. This supports a distributed MLP
dependence for the tested circuit.

**The one Part C result worth keeping:** in the *blind* condition — measurement
tools removed — the agent submitted a 24-component circuit with a **grounding
rate of 0.0**. It measured none of what it claimed, and the circuit scored
0.056 sufficiency. The grounded run hit its 20-step cap without submitting,
so the pilot gave no estimate of the effect of measurement access.
[Recovered pilot record](evidence/partc-pilot-2026-08-04.md)

## 0.4 Where the project corrected itself

This section exists because the corrections are the strongest evidence that the
rest is trustworthy.

| Claim once made | What is true | How it was caught |
|---|---|---|
| "Ablation scope dominates the other choices" | It is 3.5% as a main effect — smaller than ablation method | Variance decomposition |
| "Attribution patching under-ranks MLPs" | Only *plain* EAP does; EAP-IG is fine | Splitting correlation by component type |
| "Part B is refuted, greedy loses" | Greedy wins 34–4 | Re-running on CPU |
| "Scope is an unswept degree of freedom" | Miller et al. 2024 document granularity choices, and Glass Box tests a matched comparison | Reading the related work properly |
| "24/24 combinations fall" | 20 fall; 4 rise from already-negative values | Plotting every line instead of a summary |

---

# Part 1 — Learning path, with videos

Work top to bottom. Each topic lists the shortest thing that will actually
teach it.

## 1.1 Neural networks and backpropagation

Needed for: everything.

- **3Blue1Brown, Neural Networks** — the visual foundation.
  https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi
- **Andrej Karpathy, "The spelled-out intro to neural networks and
  backpropagation"** — builds an autograd engine from nothing in Python. If you
  do one thing on this list, do this.
  https://www.youtube.com/watch?v=VMj-3S1tku0

## 1.2 Transformers and attention

Needed for: every part of this project.

- **3Blue1Brown, "But what is a GPT?"** and "Attention in transformers" —
  the clearest visual explanation that exists.
  https://www.youtube.com/watch?v=wjZofJX0v4M
  https://www.youtube.com/watch?v=eMlx5fFNoYc
- **Karpathy, "Let's build GPT: from scratch, in code, spelled out"** — you
  will not really understand attention until you have written it.
  https://www.youtube.com/watch?v=kCc8FmEb1nY
- **The Illustrated Transformer** (reading, ~30 min) —
  https://jalammar.github.io/illustrated-transformer/

**The one idea to take away:** the *residual stream*. Every layer reads from a
shared vector and adds its result back. Nothing is overwritten. That is exactly
why we can ask "who contributed what" — and why the MLPs, which also write into
it, cannot be ignored when scoring a circuit.

## 1.3 Mechanistic interpretability

Needed for: the research contribution.

- **Neel Nanda, "A Walkthrough of Interpretability in the Wild"** — a
  line-by-line walkthrough of the IOI paper this project builds on.
  https://www.youtube.com/watch?v=gzwj0jWbvbo
- **Neel Nanda's concrete open problems / getting-started guide** (reading) —
  https://www.neelnanda.io/mechanistic-interpretability/getting-started
- **A Mathematical Framework for Transformer Circuits** (reading, hard, worth
  it) — https://transformer-circuits.pub/2021/framework/index.html
- **Anthropic, "Toy Models of Superposition"** — why features are hard to read
  off neurons. https://transformer-circuits.pub/2022/toy_model/index.html

## 1.4 Causal intervention

Needed for: patching, ablation, faithfulness — the core of the project.

- **Judea Pearl on causal inference** (interview-level intro) —
  https://www.youtube.com/watch?v=bcRCZ3W_2-U
- **Causal mediation analysis in NLP** — the framing behind activation patching.
  Read Vig et al. 2020, "Investigating Gender Bias in Language Models Using
  Causal Mediation Analysis": https://arxiv.org/abs/2004.12265

## 1.5 Sparse autoencoders

Needed for: the Concepts and Steering panels.

- **Anthropic, "Towards Monosemanticity"** (reading) —
  https://transformer-circuits.pub/2023/monosemantic-features/index.html
- **Neuronpedia** — browse real SAE features interactively.
  https://neuronpedia.org

## 1.6 Statistics used here

Needed for: reading the results honestly.

- **Bootstrap confidence intervals** — StatQuest:
  https://www.youtube.com/watch?v=Xz0x-8-cgaQ
- **Multiple comparisons and family-wise error** — why Holm–Bonferroni:
  https://www.youtube.com/watch?v=rMuNniCTsOw
- **Submodularity and greedy algorithms** — why greedy has *no* guarantee here:
  https://www.youtube.com/watch?v=6ThJ2sZ6i9U

## 1.7 The engineering stack

- **PyTorch in 60 minutes** —
  https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html
- **TransformerLens docs** — the hook system this project is built on.
  https://transformerlensorg.github.io/TransformerLens/
- **FastAPI tutorial** — https://fastapi.tiangolo.com/tutorial/
- **React + Vite** — https://react.dev/learn
- **LangGraph** — the agent state machine.
  https://langchain-ai.github.io/langgraph/tutorials/introduction/

---

# Part 2 — The code, file by file

The architecture is five layers. Each depends only on the ones below it.

```
Layer 4  glassbox/agent/      an LLM runs the investigation
Layer 3  frontend/            React UI
Layer 2  glassbox/api/        FastAPI HTTP surface
Layer 1½ glassbox/analysis/   the interpretability operations
Layer 1  glassbox/model/      model loading + hooks
         glassbox/session.py  one loaded model, shared
```

## 2.1 Foundation

### `glassbox/session.py` (204 lines)

Owns exactly one loaded model. This matters on an 8 GB laptop: loading GPT-2
twice is the difference between working and swapping.

```python
session = Session.load("gpt2-small", device="cpu")
logits, cache = session.run_with_cache("When Mary and John went to the store, John gave a drink to")
```

It also holds a **bounded activation cache**, so the UI can ask for the same
activations repeatedly without recomputing, and helper methods for tokenisation
and logit differences — the metric every causal score normalises by.

**Key design decision:** `device` is a parameter, not a global. This became
important later; see §2.4 on determinism.

### `glassbox/model/loader.py`, `attention.py`

Thin wrappers over TransformerLens. `loader.py` maps friendly names to
HookedTransformer instances; `attention.py` extracts attention patterns as a
structured `AttentionResult` rather than a raw tensor.

## 2.2 The analysis modules — the interpretability engine

### `glassbox/analysis/components.py` (283 lines) — the vocabulary

**This is the most important file in the project**, because it is where the
research finding lives structurally.

A component is a triple: `("head", layer, index)` or `("mlp", layer, -1)`.

```python
def all_components(cfg, *, include_mlps: bool = True) -> set[Component]:
    """Every node in the model, i.e. the reference set for 'ablate everything'."""
    comps = {head(l, h) for l in range(cfg.n_layers) for h in range(cfg.n_heads)}
    if include_mlps:
        comps |= {mlp(l) for l in range(cfg.n_layers)}
    return comps
```

That `include_mlps` flag **is the paper**. Flip it and the same circuit scores
1.071 or 0.012.

The file also owns `Ablator`, the single class that performs every intervention.
Having one implementation matters: two ablation code paths would eventually
disagree, and the entire result is a comparison between ablation conditions.

Two bugs were found and fixed here, both with regression tests:

```python
elif ablation == "mean":
    # Mean over batch only — position structure is preserved.
    reps[name] = z.mean(dim=0, keepdim=True).expand_as(z)
```

The original averaged over sequence position too, which is not the standard
definition and quietly destroyed positional information.

### `glassbox/analysis/faithfulness.py` (412 lines) — the scorer

Implements sufficiency and necessity:

- **Sufficiency**: keep the circuit, ablate everything else. Did the behaviour
  survive?
- **Necessity**: ablate the circuit, keep everything else. Did it break?

Both are normalised so 0 = "no better than ablating everything" and 1 = "the
intact model". `batch_circuit_faithfulness` scores over a *distribution* of
prompts (n=64) with bootstrap confidence intervals, across
metric × ablation × **scope**.

The reference point is all-components-ablated *under the same method*, which is
what makes scores comparable across ablation types.

### `glassbox/analysis/patching.py` (285 lines) — the causal workhorse

Activation patching. Run the model on a clean prompt, cache everything; run on a
corrupted prompt; then splice one component's clean activation into the corrupt
run and see how much the answer recovers.

Validated against the literature: it rediscovers all three IOI name-mover heads
in the top 8, with the clean/corrupt logit difference flipping +3.36 → −3.53.

### `glassbox/analysis/eap.py` (299 lines) — the fast approximation

Attribution patching approximates the entire patching sweep with one backward
pass. EAP-IG improves it by integrating the gradient along a path from the
corrupted to the clean *input embedding*.

That last detail cost a debugging session. The first implementation interpolated
every node simultaneously and produced results **anti-correlated** with exact
patching (r = −0.86). The fix:

```python
e_clean = clean_cache[embed_hook]
e_corrupt = corrupt_cache[embed_hook]
for alpha in alphas:
    def interp(act, hook):
        return e_corrupt + alpha * (e_clean - e_corrupt)
    model.add_hook(embed_hook, interp, dir="fwd")
```

Only the input embedding is interpolated. Everything downstream follows from it.

### `glassbox/analysis/search.py` (403 lines) — circuit search

`FaithfulnessEvaluator` precomputes caches so each candidate circuit costs one
forward pass. `greedy_circuit_search` does EAP-IG-seeded forward selection on
*measured* sufficiency, then backward pruning. `topk_path` gives the baselines.

The `greedy_exact` control — the same search seeded by exact patching — is what
separates "the search is weak" from "the seed is weak". It is the reason Part B
has an interpretable answer.

### `glassbox/analysis/edges.py` (290 lines) — edge-level circuits

Attributes to *connections*, not just components: `L0MLP -> L9H9.v` means MLP0's
output feeds head L9H9's value input. Scores 11,298 edges per task.

The subtlety: TransformerLens needs `use_split_qkv_input`, `use_hook_mlp_in` and
`use_attn_result` enabled to expose those slots, and they are expensive. A
context manager turns them on and restores them:

```python
with _input_hooks_enabled(model):
    ...  # edge attribution here
```

### `glassbox/analysis/stats.py` (336 lines) — honest numbers

- `paired_bootstrap` — circuits scored on the same prompts must be compared
  paired, not independently.
- `holm_bonferroni` — 62 comparisons will produce ~3 false positives at
  α=0.05 without correction.
- `variance_decomposition` — with two-way interactions, which is what revealed
  that scope hides in an interaction.

### `glassbox/analysis/determinism.py` (the guard)

Refuses to run gradient work on MPS:

```python
ENV_OPT_OUT = "GLASSBOX_ALLOW_NONDETERMINISTIC_GRAD"

def check_gradient_determinism(session, *, strict: bool | None = None) -> None:
    device = str(getattr(session, "device", "")).lower()
    if "mps" not in device: return
    if os.environ.get(ENV_OPT_OUT): return
    ...
```

**Why this file exists:** the same script gave 19–16 on MPS and 34–4 on CPU.
Forward passes are bit-identical; the backward pass is not, and that is enough
to reorder an attribution ranking and change the circuit the search finds.

### Others

- `logit_lens.py` (144) — decode the residual stream at every layer. On IOI,
  " Mary" climbs from rank ~46,000 to rank 0 by layer 10.
- `ablation.py` (154) — zero/mean ablation of heads; demonstrates IOI
  self-repair, where backup name movers take over when the primary is removed.
- `sae.py` (195) — pretrained sparse autoencoders via `sae_lens`, with
  Neuronpedia labels.
- `steering.py` (110) — amplify an SAE feature mid-generation ("Golden Gate
  GPT-2").
- `attribution.py` (154) — direct logit attribution: split a predicted token's
  logit into exact per-component contributions. Recovers the *negative* name
  movers (L10H7, L11H10) as top suppressors.

## 2.3 Tasks — `glassbox/tasks/`

Three behaviours with deliberately unrelated mechanisms, so a shared instability
implicates the method rather than one task.

| File | Task | Mechanism |
|---|---|---|
| `ioi.py` (221) | "John gave a drink to ___" → Mary | Attention copies a token already present |
| `greater_than.py` (181) | Numeric comparison | The answer appears nowhere in the prompt |
| `acronym.py` (182) | Acronym letters | Sub-token feature extraction |

`base.py` (323) defines the `Task` protocol and — importantly — `screen_task`:

```python
@dataclass
class TaskViability:
    accuracy: float
    separation: float
    answer_position_gap: float
    position_confounded: bool
```

**This screen caught two real errors.** An attribute-binding task was at chance
(0.50 accuracy) and was deleted rather than reported. A reverse-lookup task
scored 0.98 with the answer first and 0.02 with it second — a model reading
position, not solving a task. The same check fired on this project's own IOI
generator, which now balances ABB/BAB orderings.

## 2.4 The agent — `glassbox/agent/`

Layers 1–3 automate the *measurement*. This layer automates the
*investigation*: forming a hypothesis, choosing an experiment, deciding when the
evidence is enough.

### `tools.py` (424) — the engine as an LLM tool surface

Tools are split into **observational** (describe the model) and **causal**
(intervene on it), each charging a forward-pass budget. The split is the point:
only causal tools can ground a claim.

### `graph.py` (320) — the state machine

LangGraph: hypothesise → experiment → measure → revise → commit, with the
stopping rule as an explicit node.

One fix worth understanding. LangGraph's default is to re-raise tool errors,
which ends the episode. That is wrong for a benchmark:

```python
def _tool_error_message(exc: Exception) -> str:
    """Turn a tool failure into something the agent can recover from.
    ...an agent that mistypes a component has made a formatting slip, not a
    mechanistic error. Killing the run there measures JSON discipline rather
    than the ability to find a circuit."""
```

An agent emitted `["mlp", -1]` and killed a whole run. Now it gets told what
the valid forms are and retries on its own budget.

### `llm.py` (193) — provider-agnostic

Resolves the model from whichever API key is present: Anthropic, Google AI
Studio, Groq or OpenRouter. Three have free tiers.

This is not just convenience — a reviewer's first question about Part C is
"would this hold with a different model?", and a harness pinned to one vendor
cannot answer it. Provider and model are written into the results JSON, because
`gemini-3.6-flash` and `claude-opus-5` are not interchangeable evidence.

### `eval.py` (332) — the benchmark

Scores the agent on a **held-out prompt split it never saw**, against top-k EAP,
greedy search, the published circuit, and a random baseline. Also reports the
**grounding rate**: the fraction of submitted components the agent actually
measured. Anything below 1.0 was asserted, not found.

## 2.5 API — `glassbox/api/`

`app.py` (462) exposes one endpoint per capability over HTTP, with a single
`Session` behind a lock (one model, many requests). `schemas.py` (126) does
Pydantic validation.

The agent endpoints are asynchronous — `POST /api/agent/start` returns a run id,
`GET /api/agent/status/{id}` polls — because an episode takes minutes.

## 2.6 Frontend — `frontend/src/`

React + Vite + Tailwind. Panels are grouped **Observe → Intervene → Measure →
Automate**, and the order is an argument: looking suggests explanations, only
breaking tests them, only measuring says how much you caught.

Two components carry the explanation everywhere:

- **`ModelMap.jsx`** (144) — the live 12×12 head grid plus MLP column. Blue
  supports the answer, red suppresses it.
- **`Anatomy.jsx`** (266) — an SVG transformer with a highlight that moves.
  Each panel passes `active` so the same picture answers "which part am I
  touching?"

The `FaithfulnessPanel` exposes the **scope toggle** as a visible control, which
is the research finding made operable. `circuit.jsx` (51) holds the shared
circuit state, so a head clicked in the patching heatmap can be ablated, scored,
and compared without retyping.

## 2.7 Experiments — `scripts/`

| Script | Produces |
|---|---|
| `exp_faithfulness_grid.py` | The 576-cell grid (Part A) |
| `exp_circuit_search.py` | Greedy vs top-k, held-out scored (Part B) |
| `exp_attribution_quality.py` | EAP vs EAP-IG, split by heads/MLPs |
| `exp_scope_decomposition.py` | The MLP0 control |
| `exp_edge_circuits.py` | Edge-level attribution |
| `exp_agent_discovery.py` | Part C, with `--blind-control` |
| `fig_scope_effect.py` | The paper's figure |
| `analyse_grid.py` | Grid analysis that never averages across a sign flip |

Plus `demo_*.py` — one runnable demo per capability, each of which also
*validates* it.

## 2.8 Manuscript sources — `paper/`

`paper_ieee.tex` builds the focused draft from `abstract_ieee_6page.tex` and
`body_ieee_6page.tex`. The longer `paper.tex` draft uses `abstract.tex` and
`body.tex`. `make_tables.py` generates measurement tables from the saved
experiment JSON. [Research evidence and replay instructions](../RESEARCH.md)

# Part 3 — Running everything

```bash
# Setup
pip install -e '.[api,agent,dev]'

# Tests (no model download, ~4s)
pytest

# The web app
python -m uvicorn glassbox.api.app:app --port 8000   # terminal 1
cd frontend && npm install && npm run dev            # terminal 2
# → http://localhost:5173

# The experiments. --device cpu is not optional for anything
# with a gradient in it; see §2.4.
python scripts/exp_faithfulness_grid.py    --n-pairs 64
python scripts/exp_circuit_search.py       --n-pairs 64 --device cpu
python scripts/exp_attribution_quality.py  --n-pairs 64 --device cpu
python scripts/exp_edge_circuits.py        --n-pairs 64 --device cpu
python scripts/exp_scope_decomposition.py  --n-pairs 64

# Part C (needs any one LLM API key — three providers have free tiers)
export GOOGLE_API_KEY=...        # https://aistudio.google.com/apikey
python scripts/exp_agent_discovery.py --seeds 5 --blind-control

# The paper
python scripts/fig_scope_effect.py
python paper/make_tables.py && python paper/make_tables.py --wide
tectonic -X compile paper/paper_ieee.tex --outdir paper
```

---

# Part 4 — Defending it

The five objections a reviewer or examiner will actually raise.

**"GPT-2 small is tiny — why does this generalise?"**
The claim is about an *evaluation convention*, not about GPT-2. If a metric
gives two different answers on the most-studied circuit in the field, that is a
problem with the metric wherever it is applied. Three mechanistically unrelated
tasks show the same effect, which is what separates a methodology claim from a
model claim.

**"You only tested one model."**
True, and it is stated in Limitations rather than buried. The harness supports
Pythia-160M and the full three-task grid has been run on it.

**"MLP0 is really the embedding, so your effect is trivial."**
The strongest objection, and it is answered with data rather than argument.
MLP0 alone *does* reproduce the full collapse — that is reported openly. But
holding MLP0 fixed still costs 0.155–0.505 across six circuit–task pairs. The
all-but-MLP0 column is recommended as the reportable headline precisely because
it is immune to this objection.

**"Node-level circuits are outdated; the field does edges."**
Edge-level analysis was run. MLPs are incident to 92–100% of the top 25 edges,
and the scope effect persists. The argument applies to edges *a fortiori*.

**"Isn't this already known? Miller et al. list granularity."**
They do, and the paper says so in the Background. They *name* the axis and show
seven published analyses disagreeing on it. Nobody had isolated it — held
everything else fixed and measured what it costs. That is the contribution, and
Miller's Table 2 is now cited as third-party evidence that the inconsistency is
real.

---

# Part 5 — What to do next

In dependency order:

1. **Broader model coverage.** The GPT-2/Pythia comparison is complete, but two
   small models do not establish generality.
2. **Part C at scale.** Needs a larger API quota — ≥5 seeds × 2 conditions ×
   3 tasks ≈ 450 requests.
3. **MIB.** An externally comparable number.
4. **Submit.** BlackboxNLP's reproducibility track is the natural home; the IEEE
   build exists for a venue that requires that format. See `paper/BASELINES.md`
   for the venue analysis.
