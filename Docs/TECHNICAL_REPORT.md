# Glass Box: A Technical Report

**Anatomy of a Thought — An Interactive Framework for Mechanistic Interpretability of Transformer Language Models**

Final-year B.E./B.Tech Computer Science Engineering capstone

---

## Abstract

Mechanistic interpretability seeks to explain a neural network's behaviour in
terms of the internal components that produce it. The standard way to check
such an explanation is *faithfulness*: ablate everything outside a proposed
circuit and ask how much of the behaviour survives. This report describes Glass
Box, a system that implements the post-2023 interpretability stack end to end —
activation patching, ablation, faithfulness scoring, sparse autoencoders,
feature steering, attribution patching, edge-level attribution, and an
autonomous LLM agent that drives the whole loop — and the research finding that
came out of building it.

The experiment varies which components count as *everything else*. Several
published evaluations ablate other attention heads and leave the MLP sublayers
active. Miller et al. (2024) document disagreement about this choice. Holding the circuit, prompts, metric,
corruption, and ablation method fixed and varying only whether MLPs are
ablatable, the canonical name-mover circuit for indirect object identification
in GPT-2 small scores **1.071** sufficiency under one scope and **0.012** under
the other. All 24 configurations tested move by more than 0.2 (median 0.584).
The effect reverses exactly when MLPs join the circuit, survives holding MLP0
fixed, and remains visible when scoring node circuits derived from edge rankings.

Direct logit attribution assigns MLPs **12.2%** of the combined head and MLP
contribution to the logit difference. In the restoration experiment, nine of
twelve MLPs were required to recover 90% of the score. In Pythia-160M the same
direction appears in all twelve matched configurations, with a median effect
roughly one-third as large. The difference is consistent with serial attention
and MLPs in GPT-2 and parallel blocks in Pythia.

Three further results follow from the same apparatus. Ablation scope is nearly
invisible to standard robustness analysis (3.5% as a main effect). Plain
attribution patching ranks MLPs at chance (r = −0.04) while its aggregate
correlation looks healthy; integrated gradients repair this, and a search
seeded on the repaired ranking beats top-*k* in 34 of 62 corrected comparisons.
And 37.7% of measured sufficiency values fall outside [0,1], the interval
within which the score is read as a fraction.

The local workbench and released model experiments ran on an 8 GB
Apple-Silicon laptop.

---

## 1. Introduction

### 1.1 The problem

A transformer language model with 124 million parameters can complete "When
Mary and John went to the store, John gave a drink to ___" with " Mary" at 68%
probability. Nobody programmed that behaviour. It emerged from gradient descent
on text, and the parameters that produce it are a matrix of numbers with no
labels.

Mechanistic interpretability is the attempt to recover an explanation anyway:
to identify which components implement which behaviour, and — critically — to
*check* that the identification is correct rather than merely plausible.

### 1.2 Why checking is the hard part

Early interpretability work read attention weights and told stories about them.
The field has since established that attention weights are an unfaithful
explanation: a head can attend strongly to a token and do nothing with it.
The response was to move to *causal* methods. Instead of observing, intervene:
change a component's activation and see whether the output changes.

This gives faithfulness scoring. Given a proposed circuit **C**:

- **Sufficiency** — ablate everything except C. Does the behaviour survive?
- **Necessity** — ablate C itself. Does the behaviour break?

Both are normalised so 0 means "no better than ablating everything" and 1 means
"as good as the intact model", which is what licenses reading sufficiency as a
fraction of behaviour explained.

### 1.3 The gap this report addresses

Both definitions depend on *what is in the ablatable set*. Write **A** for that
set, `m(·)` for the behavioural metric, and `abl(S)` for a forward pass with the
components in S replaced. Then:

```
                 m(abl(A \ C))  −  m(abl(A))
    suff(C)  =  ─────────────────────────────
                    m(∅)       −  m(abl(A))
```

**A appears in the numerator *and* the denominator, and it is not reported.**
If A is the attention heads alone, the MLPs run untouched in every condition
including the reference point `m(abl(A))`, so whatever they contribute is
silently credited to the circuit. If A is heads ∪ MLPs, it is not.

Miller et al. (2024) list this among six methodological choices and tabulate
seven published analyses disagreeing on it. They do not isolate it. This report
does.

### 1.4 Contributions

1. The first controlled measurement of ablation scope (§4).
2. A mechanistic account of why the MLPs matter, and a cross-architecture
   test that the account predicts (§5).
3. An explanation for why standard robustness analysis misses it (§6).
4. A metric result: 37.7% of sufficiency values leave [0,1] (§7).
5. A correction to the attribution-patching literature, and a circuit search
   that beats top-*k* under multiplicity correction (§8).
6. Two reusable screens and one reproducibility hazard (§9, §10).
7. A complete interactive system (§3) that makes the scope choice visible.

---

## 2. Background

### 2.1 Transformer architecture

A decoder-only transformer processes a sequence of tokens through L
near-identical layers. The organising idea is the **residual stream**: a vector
per token position that every layer reads from and adds to. Nothing is
overwritten.

```
tokens → embedding → [ layer 0 ] → [ layer 1 ] → … → unembedding → logits
                          ↑ ↓          ↑ ↓
                     residual stream (shared)
```

Each layer contains two sublayers:

- **Multi-head attention.** Moves information *between* positions. GPT-2 small
  has 12 heads per layer, 144 total. Each head computes queries (what am I
  looking for), keys (what do I offer), and values (what I copy).
- **MLP.** A two-layer feedforward network operating on one position at a
  time. Roughly two-thirds of the model's parameters live here.

The residual stream is what makes interpretability tractable: because
contributions are *added*, one can ask who contributed what. It is also why the
MLPs cannot be ignored — they write into the same stream the heads write into.

### 2.2 Circuits

A circuit is a subgraph of components hypothesised to implement a behaviour.
The canonical example is the **IOI circuit** (Wang et al., 2022) for indirect
object identification, whose best-known part is three *name-mover heads* —
L9H9, L9H6, L10H0 — that attend to the correct name and copy it forward.

### 2.3 The intervention toolkit

| Method | What it does | Cost |
|---|---|---|
| Logit lens | Decode the residual stream at each layer | 1 forward pass |
| Activation patching | Splice a clean activation into a corrupt run | 1 pass per component |
| Ablation | Replace an activation with zero / mean / resample | 1 pass |
| Attribution patching (EAP) | First-order approximation of the sweep | 1 backward pass |
| EAP-IG | Same, integrated along an input path | ~10 backward passes |
| Direct logit attribution | Decompose a logit into per-component writes | 1 forward pass |

---

## 3. System design

### 3.1 Architecture

Five layers, each depending only on those below it.

```
Layer 4   glassbox/agent/       LangGraph agent drives the investigation
Layer 3   frontend/             React + Vite + Tailwind SPA
Layer 2   glassbox/api/         FastAPI, one endpoint per capability
Layer 1½  glassbox/analysis/    the interpretability operations
Layer 1   glassbox/model/       loading + hooks (TransformerLens)
          glassbox/session.py   one loaded model, shared
```

### 3.2 The 8 GB constraint

Everything targets an Apple-Silicon MacBook Air. Three decisions follow:

1. **`Session` loads the model once.** Loading GPT-2 twice is the difference
   between working and swapping.
2. **The activation cache is bounded.** The UI reads the same activations
   repeatedly; an unbounded cache would exhaust memory in a session.
3. **SAEs load on demand and evict** (`SAEBank`).

### 3.3 The component vocabulary

The most consequential design decision in the codebase:

```python
Component = tuple[str, int, int]      # ("head", 9, 9) or ("mlp", 5, -1)

def all_components(cfg, *, include_mlps: bool = True) -> set[Component]:
    comps = {head(l, h) for l in range(cfg.n_layers) for h in range(cfg.n_heads)}
    if include_mlps:
        comps |= {mlp(l) for l in range(cfg.n_layers)}
    return comps
```

That `include_mlps` flag *is* the research finding. A single `Ablator` class
performs every intervention, because two ablation code paths would eventually
disagree and the entire result is a comparison between ablation conditions.

### 3.4 Making the choice visible

The frontend exposes scope as a labelled control on the Faithfulness panel,
with a warning when heads-only is selected. This is treated as part of the
contribution rather than packaging: a choice that is hard to see is a choice
that goes unreported, which is how the field arrived at the situation this
report describes.

---

## 4. Result 1 — Ablation scope changes the verdict

### 4.1 Method

The experiment holds constant everything a robustness study would vary —
corrupt patching, logit difference, canonical templates, the corruption the
circuit was published under — and varies only whether MLPs are ablatable.

Three tasks with deliberately unrelated mechanisms, so a shared instability
implicates the methodology rather than one behaviour:

| Task | Behaviour | Mechanism |
|---|---|---|
| IOI | "John gave a drink to ___" → Mary | Attention copies a token already present |
| greater-than | Numeric comparison | Answer appears nowhere in the prompt |
| acronym | Acronym letters | Sub-token feature extraction |

The full grid is **576 cells**: 3 tasks × up to 3 circuits × 2 template sets ×
2 corruptions × 2 scopes × 3 metrics × 4 ablation methods, each at n = 64 with
bootstrap confidence intervals.

### 4.2 The headline

| Circuit | Heads only | Heads + MLPs | Δ |
|---|---|---|---|
| IOI name movers | **1.071** | **0.012** | 1.059 |
| IOI literature | 0.828 | 0.095 | 0.733 |
| IOI eap_ig_top8 | 1.370 | 0.834 | 0.536 |
| greater-than literature | 0.796 | 0.004 | 0.792 |
| greater-than eap_ig_top8 | 0.565 | 0.322 | 0.244 |
| acronym eap_ig_top8 | 0.831 | 0.387 | 0.444 |

All **24** standard-protocol configurations move by more than 0.2. Median
absolute swing 0.584, range 0.205–1.292. Discovered circuits show it as well as
published ones, so it is not an artifact of how humans draw circuits.

### 4.3 The direction is not uniform, and that is reported

In 20 of 24 configurations heads-only scores higher — the direction that
matters, since the narrower scope flatters the circuit. In the remaining four
(all IOI under the `abc` corruption) it scores *lower*, but in each of those the
heads-only value is already negative (−1.296 to −0.503), meaning the circuit
alone performs worse than ablating everything. Widening the scope moves those
toward zero rather than inflating them.

### 4.4 Ruling out an implementation artifact

The obvious alternative explanation is that widening the ablatable set breaks
the forward pass for unrelated reasons. It does not: **adding the MLPs to the
circuit restores sufficiency to its heads-only value exactly.** The missing
sufficiency is recovered by precisely the components that were newly ablated.

### 4.5 The MLP0 objection

MLP0 in GPT-2 acts as an extended token embedding, so a critic can dismiss the
result as "ablating MLP0 corrupts the input". This is answered with data, and
both halves are reported:

| Task / circuit | No MLPs | MLP0 only | All but MLP0 | All MLPs | Drop |
|---|---|---|---|---|---|
| ioi / name_movers | 1.071 | 0.012 | 0.565 | 0.012 | 0.505 |
| ioi / literature | 0.828 | 0.003 | 0.439 | 0.095 | 0.389 |
| greater_than / literature | 0.796 | 0.009 | 0.473 | 0.004 | 0.323 |
| acronym / eap_ig_top8 | 0.831 | 0.831 | 0.387 | 0.387 | 0.444 |

**MLP0 alone does reproduce the full collapse** — the objection is not a
strawman. **And** holding MLP0 fixed still costs 0.155–0.505. The
all-but-MLP0 variant is the recommended reportable headline because it is
immune to the objection and still large.

---

## 5. Result 2 — What the MLPs are actually doing

Showing *that* MLPs matter invites the question of *what they do*. The answer
rules out both readings that would make the result uninteresting.

### 5.1 They barely write the answer

Direct logit attribution projects each component's write into the final
residual stream onto the correct-minus-distractor direction:

| | Mean direct contribution | Share |
|---|---|---|
| 144 attention heads | +3.530 | 87.8% |
| 12 MLPs | +0.491 | **12.2%** |

The low direct attribution and the low sufficiency of the circuit when MLPs
are ablated are consistent with MLPs indirectly supporting the head circuit.
The two measurements characterize that dependency at the block level.

### 5.2 No single MLP carries it

Ablating each MLP alone:

| MLP | Necessity |
|---|---|
| L0MLP | +0.863 |
| L1MLP | +0.036 |
| L10MLP | +0.033 |
| L5MLP | +0.031 |

L0MLP dominates individually and everything else looks inert. But individual
necessity is the wrong lens, because components compose.

### 5.3 The contribution is diffuse

Adding MLPs back to the name-mover circuit in descending order of individual
necessity:

| MLPs added | 0 | 1 | 2 | 4 | 6 | 8 | 9 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| Sufficiency | 0.012 | 0.565 | 0.654 | 0.734 | 0.791 | 0.915 | 0.971 | 1.009 | **1.071** |

Two things follow. The curve terminating **exactly** at the heads-only score is
§4.4's reversal argument measured continuously rather than at a point. And
practically, "add the important MLPs" is not an available repair: **nine of
twelve** are needed for 90%. A head-only circuit is not slightly incomplete; it
is missing a contribution spread across most of the network's depth.

### 5.4 A second architecture

Repeating the grid on Pythia-160M separates "fact about the evaluation" from
"fact about GPT-2". The answer is split, and both halves matter.

| Model | Attn/MLP | n | Median \|Δ\| | Range | Falls |
|---|---|---|---|---|---|
| gpt2-small | serial | 12 | 0.427 | 0.205–0.536 | 10/12 |
| pythia-160m | parallel | 12 | 0.134 | 0.006–2.246 | 12/12 |

Matched on the discovered circuit — the only type both models have — the
**direction replicates without exception** (12/12 on Pythia versus 10/12 on
GPT-2), while the **magnitude is roughly three times smaller**.

GPT-2 runs attention and MLP **in series**, so each layer's MLP consumes that
layer's attention output. Pythia runs them **in parallel**, so both read the
same residual input. The smaller median effect is consistent with this
architectural difference. The comparison uses two separately trained models
and does not isolate the effect of coupling.

---

## 6. Result 3 — Why standard analysis misses it

Decomposing variance across the full grid, main effects plus two-way
interactions:

| Factor | Variance explained | Swing |
|---|---|---|
| ablation | 12.7% | 0.57 |
| corruption | 12.6% | 0.66 |
| task | 11.3% | 0.54 |
| circuit | 6.4% | 0.44 |
| ablation × corruption | 5.7% | 1.19 |
| **scope × circuit** | **5.4%** | 0.74 |
| **scope** | **3.5%** | 0.24 |

A study reporting a ranked table of main effects concludes that scope is minor.
That conclusion is an artifact of averaging: under zero and mean ablation
sufficiency is near zero under either scope, so the scope difference has
nothing to move, and averaging those cells dilutes an effect concentrated where
the field actually works.

Miller et al. document granularity as an evaluation choice. The matched
comparisons here report the effect under corrupt-patching and logit difference.
Reporting those comparisons alongside the main effects shows how averaging
over ablation methods can dilute a protocol-specific effect.

---

## 7. Result 4 — Sufficiency is often not a fraction

| Slice | Below 0 | Above 1 | Outside [0,1] |
|---|---|---|---|
| All 576 cells | 29.0% | 8.7% | **37.7%** |
| Standard protocol | 27.1% | 6.2% | 33.3% |
| Zero ablation | 54.9% | 0.0% | 54.9% |
| Mean ablation | 15.3% | 17.4% | 32.6% |

Neither tail is a bug — the score does what it was defined to do. The problem is
interpretive. A number outside [0,1] cannot be read as a fraction of behaviour
explained, and a reader comparing 0.83 from one paper with 0.91 from another is
entitled to know how often that comparison is meaningless.

---

## 8. Result 5 — Attribution quality and circuit search

### 8.1 Plain EAP ranks MLPs at chance

Rank correlation with exact patching, split by component type:

| Task | Method | r (all) | r (heads) | r (MLPs) |
|---|---|---|---|---|
| ioi | eap | 0.16 | 0.19 | **−0.04** |
| ioi | eap_ig | 0.71 | 0.71 | 0.72 |
| greater_than | eap | 0.59 | 0.50 | 0.87 |
| greater_than | eap_ig | 0.86 | 0.83 | 0.97 |
| acronym | eap | 0.21 | 0.07 | 0.92 |
| acronym | eap_ig | 0.68 | 0.63 | 0.90 |

The aggregate is computed over 156 components of which 144 are heads, so a
healthy-looking aggregate (0.16) conceals a ranking that is worthless on the
twelve components carrying the behaviour. **This is likely part of why it has
gone unreported: the usual diagnostic does not separate the two populations.**

An earlier reading — that attribution patching *as a family* under-ranks MLPs —
was wrong and is corrected. EAP-IG ranks them well. The surviving claim is
specific to plain first-order EAP.

### 8.2 Faithfulness-guided search

Greedy forward selection on *measured* sufficiency, seeded by EAP-IG, with
backward pruning, under heads-and-MLPs scope. Baselines: top-*k* on each
ranking, plus `greedy_exact` (identical search, exact seed) as the control that
separates a weak search from a weak seed.

Held-out sufficiency on IOI:

| k | greedy | greedy_exact | topk_eap | topk_exact |
|---|---|---|---|---|
| 3 | 0.473 | 0.473 | 0.509 | 0.384 |
| 5 | 0.691 | 0.601 | 0.641 | 0.443 |
| 8 | 0.869 | 0.750 | 0.868 | 0.588 |
| 10 | **0.998** | 0.872 | 0.944 | 0.737 |

Across 62 paired comparisons at n = 64 with Holm–Bonferroni correction:
**34 significant wins, 4 losses, 24 not significant.** The four losses are at
greater-than k=4 and IOI k=2, where every method scores near zero.

**Greedy has no approximation guarantee here.** Sufficiency is not submodular —
components combine superadditively, visible in the table above: every method
scores ≈0.001 at k=1 and 0.384–0.473 at k=3. No singleton explains anything; a
triple explains almost half. Greedy is a heuristic, and the empirical result is
the whole justification.

---

## 9. Result 6 — A reproducibility hazard

This changed one of the report's own conclusions.

The first run of the search experiment executed on the Apple Metal (MPS)
backend and produced **19 wins against 16 losses** — written up as a refutation
of the hypothesis. Re-running the identical script on CPU produced **34 wins
against 4 losses**, with scripts, seeds, data and model unchanged.

**Cause:** gradient computation on MPS is not reproducible *across processes*.
Forward-only results are bit-identical between runs; the backward pass is not,
and the discrepancy is large enough to reorder an attribution ranking. Because
the search is seeded by that ranking, a non-deterministic seed propagates into
a different circuit and a different score. Every gradient method inherits this.

**Mitigation:** `glassbox/analysis/determinism.py` checks gradient determinism
at session construction and refuses to run gradient-dependent experiments on
MPS unless an environment variable explicitly opts out.

This matters beyond one project: the affected hardware is the default for a
large fraction of researchers running small-model interpretability on laptops,
and the failure is silent. Nothing crashes; the numbers merely differ, by enough
to invert a conclusion.

---

## 10. Validation and engineering practice

### 10.1 Reproducing the literature

| Check | Expected | Obtained |
|---|---|---|
| IOI name movers in top-8 by patching | L9H9, L9H6, L10H0 | All three |
| Clean → corrupt logit difference | Large sign flip | +3.36 → −3.53 |
| Logit lens on IOI | " Mary" reaches rank 0 | Rank ~46k → 0 by layer 10 |
| DLA negative name movers | L10H7, L11H10 suppress | Both recovered |
| EAP vs exact correlation | High | 0.92 |

### 10.2 Screening before scoring

Every task is screened on accuracy, top-1 rate, clean–corrupt separation, and
the accuracy gap between prompts whose answer appears first versus second. The
screen fired twice: an attribute-binding task at chance (0.50 accuracy) was
discarded rather than reported, and a reverse-lookup task scoring 0.98/0.02 by
answer position was a model reading position, not solving a task. It also fired
on this project's own IOI generator, which now balances both orderings.

### 10.3 Tables generated, not typed

The table generator reads the saved measurements under `outputs/`. Commands
for checking the artifact hashes and regenerating the tables are listed in
[the research evidence guide](../RESEARCH.md).

### 10.4 Tests

The test suite runs without model downloads. It covers faithfulness
normalization, component and ablation definitions, statistical tests, provider
resolution, edge attribution, and the MIB export format.

---

## 11. Limitations

**Two models, both small.** §5.4 adds Pythia-160M, but two points do not
establish a trend and neither model exceeds 160M parameters. The Pythia grid
compares the discovered circuits across all three tasks. The published
GPT-2 circuits are specific to that model.

**MLP0.** MLP0 alone reproduces the full collapse. Readers who consider it part
of the embedding should read the all-but-MLP0 column as the result — smaller,
still large.

**Task-specific.** greater-than uses a two-token readout rather than the
set-based probability difference of the original paper, so absolute values are
not comparable to it. No published head-level reference circuit exists for
acronyms.

**Scope is binary.** Heads versus heads-with-MLPs, plus the MLP0 decomposition.
Attention sublayers could be decomposed into per-head query/key/value paths.

**No MIB score.** Circuits are exported in MIB's submission format and validated
structurally against its reference example — same top-level keys, same cfg
keys, all 158 nodes, and every emitted edge name present in its vocabulary —
but running its evaluation needs its datasets and harness.

**The agent experiment is a pilot.** The blind condition submitted a
24-component circuit with a grounding rate of 0 and scored 0.056
sufficiency. The grounded condition hit its step cap without submitting, so
the pilot gives no estimate of the effect of measurement access.
[Recovered pilot record](evidence/partc-pilot-2026-08-04.md)

---

## 12. Conclusion

A sufficiency score without its ablation scope is not interpretable. The same
circuit on the same prompts scores 1.071 or 0.012 depending on a choice
individual papers rarely state and that no prior study had isolated. The effect
appears in every configuration measured, and is nearly invisible to standard
robustness analysis because it is concentrated in the standard protocol.

The mechanism is now understood: the MLPs write little of the answer directly
but enable the heads that do, and the contribution is diffuse enough that no
small repair exists. A head-only circuit is not slightly incomplete.

**Three recommendations:**

1. **Report the ablation scope alongside every faithfulness number.**
2. **Prefer the widest defensible scope.** Where MLP0 is contested, report the
   all-but-MLP0 variant.
3. **When a variance decomposition says a factor is minor, check whether it is
   minor in the regime you actually work in.**

The wider lesson concerns tooling. The scope choice went unreported for years
partly because it was invisible — a default buried in a helper function rather
than a control anyone had to set. Glass Box makes it a labelled toggle. A choice
that is hard to see is a choice that goes unreported.

---

## References

1. Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2023).
   *Interpretability in the Wild: a Circuit for Indirect Object Identification
   in GPT-2 Small.* ICLR. arXiv:2211.00593
2. Conmy, A., Mavor-Parker, A. N., Lynch, A., Heimersheim, S., Garriga-Alonso,
   A. (2023). *Towards Automated Circuit Discovery for Mechanistic
   Interpretability.* NeurIPS. arXiv:2304.14997
3. Miller, J., Chughtai, B., Saunders, W. (2024). *Transformer Circuit
   Faithfulness Metrics Are Not Robust.* COLM. arXiv:2407.08734
4. Syed, A., Rager, C., Conmy, A. (2023). *Attribution Patching Outperforms
   Automated Circuit Discovery.* arXiv:2310.10348
5. Hanna, M., Pezzelle, S., Belinkov, Y. (2024). *Have Faith in Faithfulness.*
   COLM. arXiv:2403.17806
6. Hanna, M., Liu, O., Variengien, A. (2023). *How Does GPT-2 Compute
   Greater-than?* NeurIPS. arXiv:2305.00586
7. García-Carrasco, J., Maté, A., Trujillo, J. (2024). *How Does GPT-2 Predict
   Acronyms?* AISTATS. arXiv:2405.04156
8. Mueller, A., Geiger, A., Wiegreffe, S., et al. (2025). *MIB: A Mechanistic
   Interpretability Benchmark.* ICML. arXiv:2504.13151
9. Nemhauser, G. L., Wolsey, L. A., Fisher, M. L. (1978). *An Analysis of
   Approximations for Maximizing Submodular Set Functions—I.* Mathematical
   Programming 14(1), 265–294.
10. Nanda, N., Bloom, J. (2022). *TransformerLens.*
    github.com/TransformerLensOrg/TransformerLens
11. Aflalo, E., Du, M., Tseng, S.-Y., et al. (2022). *VL-InterpreT.* IEEE/CVF
    CVPR Demonstration Track. arXiv:2203.17247

---

## Appendix A — Replaying and rerunning experiments

[Research evidence and replay commands](../RESEARCH.md) cover the saved grids,
figure and table generation, and fresh model runs. New measurements go in
`runs/`. For an interactive session, use the [setup guide](../README.md).

## Appendix B — Module index

| Module | Lines | Purpose |
|---|---|---|
| `analysis/components.py` | 283 | Component vocabulary + the `Ablator`. Where the finding lives structurally |
| `analysis/faithfulness.py` | 412 | Sufficiency/necessity over prompt distributions with CIs |
| `analysis/search.py` | 403 | Greedy faithfulness-guided search + top-*k* baselines |
| `analysis/stats.py` | 336 | Paired bootstrap, Holm–Bonferroni, variance decomposition |
| `analysis/eap.py` | 299 | Attribution patching + EAP-IG |
| `analysis/edges.py` | 290 | Edge-level attribution |
| `analysis/patching.py` | 285 | Activation patching |
| `analysis/mib.py` | 170 | MIB submission format export |
| `analysis/determinism.py` | 90 | The MPS gradient guard |
| `agent/tools.py` | 424 | Engine as an LLM tool surface, observational vs causal |
| `agent/eval.py` | 332 | Held-out benchmark + grounding rate |
| `agent/graph.py` | 320 | LangGraph state machine |
| `agent/llm.py` | 193 | Provider-agnostic model resolution |
| `api/app.py` | 462 | FastAPI, one endpoint per capability |
| `tasks/base.py` | 323 | Task protocol + viability screening |
