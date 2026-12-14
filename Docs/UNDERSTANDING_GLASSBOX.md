# Understanding Glass Box

## A complete guide to the project: what it is, the science behind it, what we found, and how good it actually is

---

# Part 0: The short version

If you read nothing else, read this page.

**What you built.** A tool that opens up a language model (GPT-2) and lets you see, change, and *measure* the internal computations behind every word it predicts.

**What the tool is for.** Not the tool itself — tools like it exist. It is an *instrument* for producing a research finding.

**The finding.** When researchers claim "these components of the network are responsible for this behaviour," they check that claim by deleting everything *else* and seeing whether the behaviour survives. We showed that the answer depends enormously on what you count as "everything else". Miller et al. (2024) document different choices in prior work. The same famous circuit scores **1.07** or **0.01** depending purely on that unstated choice.

**Why that matters.** It means a large number of published circuit claims are measured against an inflated baseline. Not wrong, exactly — but not meaning what they appear to mean.

**Where it holds.** The scope change moves all 24 matched GPT-2 comparisons
across three controlled behaviors. Its effect also persists when the first
MLP stays active. [Research evidence and limitations](../RESEARCH.md)

---

# Part 1: The background you actually need

You do not need to already know this material. This section builds it from the ground up.

## 1.1 What a language model does

GPT-2 reads text and predicts the next word. That is all it does. Everything else — answering questions, writing code, appearing to reason — is that one operation repeated.

Concretely: you give it `"The capital of France is"` and it outputs a score (a **logit**) for every one of its ~50,000 possible next tokens. `" Paris"` gets a high score. `" banana"` gets a low one.

A **token** is roughly a word, sometimes a word-piece. `" Paris"` is one token (note the leading space — that matters, and it bit us more than once).

## 1.2 What is inside it

GPT-2 small has **12 layers**. Each layer contains:

- **12 attention heads** (144 heads total in the model)
- **1 MLP** (a small feed-forward neural network) — 12 MLPs total

So the model has **156 components** we can talk about. This number will come up constantly.

### The residual stream — the single most important idea

Picture a wide conveyor belt running from the input to the output. At every position in the sentence, there is a vector of 768 numbers travelling along this belt. This is the **residual stream**.

Each component does exactly two things:

1. **Reads** from the belt
2. **Adds** its output back onto the belt

Nothing ever *overwrites* the belt. Everything is addition. At the end, the belt's contents get multiplied by an output matrix to produce the logits.

This design — introduced in the original Transformer paper and named the "residual stream" by Anthropic's interpretability team — is why the whole field is possible. Because contributions **add**, you can ask "what did component X contribute?" and get a meaningful answer. If components multiplied or overwrote each other, that question would be much harder.

> **Source:** Vaswani et al. (2017), *Attention Is All You Need*, arXiv:1706.03762 — the original architecture.
> **Source:** Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits*, Anthropic — the residual-stream framing that mechanistic interpretability is built on. This is the single best thing to read to understand the field's mental model.

### Attention heads

An attention head moves information **between positions**. It looks at earlier words and copies something from them to the current position.

The classic example: in "When Mary and John went to the store, John gave a drink to ___", a particular head attends to the word "Mary" and copies it forward, which is why the model predicts " Mary".

Each head has three "input paths" (this matters later):
- **Q (query)** — what am I looking for?
- **K (key)** — what do I offer?
- **V (value)** — what do I actually copy?

### MLPs

An MLP processes information **at a single position** — no movement between positions. Roughly, MLPs are thought to do "lookup" and "computation" while attention does "movement."

**MLP0 is special.** In GPT-2, the very first MLP behaves less like computation and more like an *extension of the token embedding* — it enriches the raw token representation before real processing begins. Many researchers treat it as part of the input rather than part of any circuit. **This fact becomes very important in Part 4.**

## 1.3 What a "circuit" is

A **circuit** is a claim of this form:

> "These specific components, connected in this specific way, are what the model uses to do this specific task."

The most famous example is the **IOI circuit** — Indirect Object Identification.

**The task:** "When Mary and John went to the store, John gave a drink to ___" → the model should say " Mary".

Why is this interesting? The model must notice that "John" appears twice and "Mary" once, and pick the one that appears once. That is a real, non-trivial algorithm.

Wang et al. (2022) reverse-engineered this and found a circuit of 26 attention heads with named roles:

| Role | What it does |
|---|---|
| **Duplicate token heads** | Notice that "John" appears twice |
| **Previous token heads** | Track sequence position |
| **Induction heads** | Pattern-match repeated sequences |
| **S-inhibition heads** | Suppress the duplicated name |
| **Name mover heads** | Copy the *remaining* name to the output |
| **Negative name movers** | Actively push *against* the answer (yes, really) |

The three main name movers — **L9H9, L9H6, L10H0** (layer 9 head 9, etc.) — are the stars of this paper and appear throughout our project.

> **Source:** Wang, Variengien, Conmy, Shlegeris, Steinhardt (2022), *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*, arXiv:2211.00593. This is the paper our project argues with most directly.

---

# Part 2: The techniques — every method in the project, explained

## 2.1 Logit lens — "when does the model decide?"

**The idea:** the residual stream at layer 5 is the same kind of object as at layer 12. So you can apply the output matrix *early* and ask "what would the model say if it stopped here?"

**What it shows:** on IOI, " Mary" starts around rank 46,000 (essentially random) and climbs to rank 0 by about layer 10. You watch the answer form.

**Limitation:** this is **observational**. It tells you *when* something correlates with the answer, not *what caused it*.

> **Source:** nostalgebraist (2020), *interpreting GPT: the logit lens*, LessWrong.

## 2.2 Activation patching — the causal workhorse

This is the most important technique in the field.

**The setup.** Take two prompts that differ minimally:

- **Clean:** "When Mary and John went to the store, John gave a drink to" → " Mary"
- **Corrupt:** "When John and Mary went to the store, Mary gave a drink to" → " John"

We swapped the names. The structure and length are identical.

**The measurement.** Define a single number — the **logit difference**:

```
logit(" Mary") − logit(" John")
```

This is strongly positive on the clean prompt and strongly negative on the corrupt one.

**The intervention.** Run the *corrupt* prompt, but reach into the network and overwrite **one component's** activation with the value it had on the *clean* run. Re-measure.

If that single swap drags the answer back toward " Mary", that component was carrying the decisive information.

**The score:**

```
recovery = (patched − corrupt) / (clean − corrupt)
```

`1.0` means that component alone fully restores clean behaviour. `0.0` means it does nothing.

This is **causal mediation analysis**, borrowed from statistics — Judea Pearl's framework for asking "does X cause Y, or merely correlate?"

**The cost:** one forward pass per component. 156 components = 156 forward passes per prompt pair. Slow but exact.

> **Source:** Meng, Bau, Andonian, Belinkov (2022), *Locating and Editing Factual Associations in GPT* (ROME), arXiv:2202.05262 — popularised causal tracing in LMs.
> **Source:** Pearl (2001), *Direct and Indirect Effects* — the underlying causal framework.

## 2.3 Ablation — "what breaks if I remove this?"

Patching *adds* clean information into a corrupt run. **Ablation** does the opposite: it *removes* a component from a clean run and sees what breaks.

Four ways to "remove" a component, and **the choice matters enormously**:

| Method | What you write in | Character |
|---|---|---|
| **Patch** | Its value from the corrupt run | Most standard for causal work |
| **Zero** | Zeros | Simple, but pushes the model off-distribution |
| **Mean** | Its average value over a dataset | Stays on-distribution |
| **Resample** | Another prompt's value | An "interchange intervention" |

**A real bug we found and fixed here:** our mean ablation was averaging over batch **and sequence position**, collapsing a position-varying activation into one vector. For a task like IOI — where a head's job is defined relative to *where* the names sit — this destroys exactly the structure under study. The correct version averages over the dataset at each position separately.

**A second bug:** resample ablation used a single fixed permutation. On small batches that is one noisy sample. Now it averages over several *derangements* (permutations with no fixed points).

Neither bug crashes anything. Both produce plausible-looking numbers. This is the kind of error that survives review.

## 2.4 Faithfulness — sufficiency and necessity

Here is the heart of the project.

Suppose someone hands you a circuit and says "these 3 heads do IOI." How do you check?

**Sufficiency: is the circuit enough?**

Keep the circuit's components clean. Ablate **everything else**. Does the behaviour survive?

```
sufficiency = (M_circuit_only − M_reference) / (M_full − M_reference)
```

**Necessity: is the circuit required?**

Ablate **only** the circuit. Keep everything else clean. Does the behaviour die?

```
necessity = (M_full − M_minus_circuit) / (M_full − M_reference)
```

Both land in roughly `[0, 1]`. A good circuit scores high on both: it is enough to do the job, and the job breaks without it.

**This is what turns "here is a pretty diagram" into "here is a circuit that explains 82% of the behaviour."**

Look carefully at the sufficiency formula. It contains the phrase **"ablate everything else."** That phrase is where this entire project's contribution lives. Hold that thought until Part 4.

## 2.5 Attribution patching — the fast approximation

Exact patching costs 156 forward passes. Too slow for large-scale work.

**The trick.** Patching changes the metric. A first-order Taylor expansion estimates that change *without* re-running:

```
ΔM ≈ (a_clean − a_corrupt) · ∂M/∂a
```

You get `a_clean` and `a_corrupt` from two forward passes. A **single backward pass** gives `∂M/∂a` for every activation simultaneously. So the whole 156-component sweep costs one extra backward pass instead of 156 forward passes.

**The catch.** It is a first-order approximation. It assumes the patch is small, and a clean→corrupt swap is not small. Components whose effect *saturates* — which describes attention heads, since they sit after a softmax — get mis-ranked.

**The fix: EAP-IG (Integrated Gradients).** Instead of taking the gradient at one point, average it along the straight path from corrupt to clean:

```
ΔM ≈ (a_clean − a_corrupt) · (1/m) Σ_k ∂M/∂a |_(interpolated at step k)
```

This is Integrated Gradients (Sundararajan et al. 2017) applied to circuit discovery.

**We implemented this and got it wrong the first time.** My first version interpolated *every node's* activation simultaneously. That sounds equivalent and is not — it measures each gradient in a model state that no single patch ever produces. The result **anti-correlated** with exact patching (r = −0.86). The correct version interpolates only the *input embedding* and lets the rest of the computation stay self-consistent. After the fix, EAP-IG beat plain attribution on all three tasks (r = 0.89, 0.96, 0.96 against exact patching).

> **Source:** Syed, Rager, Conmy (2023), *Attribution Patching Outperforms Automated Circuit Discovery*, arXiv:2310.10348.
> **Source:** Hanna, Pezzelle, Belinkov (2024), *Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms* — EAP-IG, arXiv:2403.17806.
> **Source:** Sundararajan, Taly, Yan (2017), *Axiomatic Attribution for Deep Networks*, arXiv:1703.01365.

## 2.6 Sparse autoencoders and steering

Not central to our finding, but part of the tool.

**The problem:** a single neuron usually does not mean one thing. It fires for several unrelated concepts — **polysemanticity**. The leading explanation is **superposition**: the model packs more concepts than it has dimensions, accepting interference.

**The fix:** train a **sparse autoencoder** (SAE) that expands 768 dimensions into ~24,000 sparse features, where each feature ideally means one thing. Feature #23031 in our GPT-2 SAE fires on "San Francisco."

**Steering:** artificially amplify a feature during generation and the model's output bends toward that concept. This is the mechanism behind Anthropic's "Golden Gate Claude" demo.

> **Source:** Bricken et al. (2023), *Towards Monosemanticity*, Anthropic.
> **Source:** Cunningham et al. (2023), *Sparse Autoencoders Find Highly Interpretable Features*, arXiv:2309.08600.
> **Source:** Templeton et al. (2024), *Scaling Monosemanticity*, Anthropic — Golden Gate Claude.

## 2.7 Automated circuit discovery

Rather than hand-analysing, can we *search* for circuits?

- **ACDC** (Conmy et al. 2023) — iteratively prune connections while keeping behaviour intact.
- **Top-k** — score every component, sort, keep the best k. Simple and standard.
- **Greedy faithfulness-guided search** (our Part B) — repeatedly add whichever component most improves *measured sufficiency*.

> **Source:** Conmy, Mavor-Parker, Lynch, Heimersheim, Garriga-Alonso (2023), *Towards Automated Circuit Discovery for Mechanistic Interpretability*, arXiv:2304.14997.

---

# Part 3: What we actually built

Four layers, cleanly separated.

## Layer 1 — The engine (`glassbox/`)

| Module | What it does |
|---|---|
| `session.py` | Loads the model **once** (critical on 8 GB) and shares it |
| `components.py` | Defines what a circuit is made of: heads **and** MLPs. One shared `Ablator` performs every intervention |
| `patching.py` | Activation patching, exact sweeps over all components |
| `ablation.py` | Lesioning components |
| `faithfulness.py` | Sufficiency and necessity, over prompt *distributions*, with confidence intervals |
| `eap.py` | Attribution patching and EAP-IG |
| `edges.py` | Edge-level circuits (which component talks to which) |
| `search.py` | Greedy faithfulness-guided search plus top-k baselines |
| `stats.py` | Paired tests, multiple-comparison correction, variance decomposition |
| `determinism.py` | Guards against a reproducibility bug we found (Part 4.5) |
| `sae.py`, `steering.py`, `logit_lens.py`, `attribution.py` | The remaining interpretability operations |

## Layer 2 — Tasks (`glassbox/tasks/`)

Three behaviours, chosen because they use **different mechanisms**:

| Task | Example | Mechanism |
|---|---|---|
| **IOI** | "Mary and John... John gave a drink to" → " Mary" | Name copying via attention |
| **Greater-than** | "The war lasted from 1732 to 17" → "45" | Numeric comparison |
| **Acronym** | "The Federal Bureau of Investigation (FB" → "I" | Sub-token feature extraction |

Using three different mechanisms is what lets us say a problem belongs to the *methodology* rather than to IOI specifically.

### Task viability screening — a contribution in itself

**A faithfulness score on a behaviour the model cannot perform is meaningless.** If the model is at chance, "the behaviour" is noise, and every circuit explains it equally badly.

Papers rarely report this. We screen every task before scoring anything: accuracy, whether the corruption actually removes the behaviour, and the clean–corrupt separation.

**This caught two real problems in our own work:**

1. We designed an attribute-binding task ("the red box and the blue cup... the cup was") specifically to be *undocumented*. **GPT-2 small performs it at chance (0.50).** We deleted it rather than publish a circuit for noise.

2. A reverse-lookup task scored **0.98 when the answer was in position one and 0.02 when it was in position two**. The model was not solving the task at all — it was always saying the first name it saw. An unbalanced prompt set would have reported "100% accuracy."

**That second problem applied to our own IOI generator.** All our templates put the answer first. A model doing nothing but "say the first name" would have scored 100%. We now balance both orderings, as Wang et al. do. After balancing, GPT-2 still scores 1.00 with a position gap of 0.00 — so it genuinely does IOI. But we only know that because we checked.

## Layer 3 — API and web interface

FastAPI backend, React frontend. Panels organised the way the method works: **Observe** → **Intervene** → **Measure**.

## Layer 4 — The agent (`glassbox/agent/`)

An LLM agent (LangGraph + Claude) that drives the whole engine: forms a hypothesis, picks an experiment, reads the numbers, revises, commits to an answer.

What makes it a benchmark rather than a chatbot with tools:

- Its answer is scored on a **held-out prompt split it never saw** — it cannot optimise its own grade
- A **blind control** removes all measurement tools, so it must answer from prior knowledge. The gap measures how much of an LLM's explanation survives being forced to test it
- A **grounding rate**: what fraction of the components it submitted did it actually measure? Below 1.0 means asserted, not found

*(This part is built but not yet run — it needs an API key.)*

---

# Part 4: What we found

## 4.1 The main finding — ablation scope

Recall the sufficiency definition: *"keep the circuit, ablate **everything else**."*

**What counts as an eligible component?**

In a head-only evaluation, "everything else" means *other heads*. The MLPs are left running.

We tested what happens if MLPs count too.

**Result (GPT-2 small, IOI, n=64, standard protocol):**

| Circuit | Ablate other **heads** | Ablate heads **and MLPs** |
|---|---|---|
| Name movers (L9H9, L9H6, L10H0) | **1.071** | **0.012** |
| Wang et al. reference heads (26 heads) | **0.828** | **0.095** |

The famous 3-head circuit looks nearly perfect under one convention and looks like it does nothing under the other. **Same circuit. Same prompts. Same model.** The only experimental change is which components can be ablated.

### Is it a bug?

**Adding all the MLPs to the retained circuit recovers the heads-only
sufficiency of 1.071.** This control ties the change to the MLP interventions.
[Restoration experiment](../outputs/mlp_mechanism/mechanism.json)

### Does it replicate?

**All 24 matched comparisons** change by more than 0.2. The score falls in
20 cases and moves toward zero from a negative value in four.

| Task | Mean swing | Range |
|---|---|---|
| IOI | 0.72 | 0.21 – 1.29 |
| Greater-than | 0.53 | 0.23 – 0.88 |
| Acronym | 0.44 | 0.43 – 0.44 |

Three different mechanisms, same problem. That is what makes it a claim about **circuit evaluation** and not about IOI.

**What this means in plain terms:** a head-only sufficiency score is not a property of the circuit. It is a property of what the experimenter chose not to remove. Reporting sufficiency without stating the scope is uninterpretable.

## 4.2 The obvious objection, and testing it

A sharp reviewer would immediately say:

> "MLP0 is basically part of the embedding. If you ablate it, you are corrupting the *input*, not removing a computation. Your finding is just 'don't destroy the input' — true but trivial."

That is a serious objection and it would have shrunk the paper. So we tested it, by splitting the scope four ways:

| Task | Circuit | Heads only | **All MLPs except MLP0** | Drop |
|---|---|---|---|---|
| IOI | Name movers | 1.071 | **0.565** | 0.51 |
| IOI | Wang et al. | 0.828 | **0.439** | 0.39 |
| Greater-than | Hanna et al. | 0.796 | **0.473** | 0.32 |
| Acronym | EAP-IG top-8 | 0.831 | **0.387** | 0.44 |

**Both things are true and we report both:**

1. MLP0 alone *does* cause the full collapse — the objection has real content
2. **The other eleven MLPs still account for roughly half of it**

So the defensible headline is the middle column. Even excluding the component a critic could dismiss, the canonical IOI circuit's sufficiency falls from 1.07 to 0.57. That version of the claim cannot be waved away.

## 4.3 Why the main effect can appear small

We ran a **variance decomposition**: across all 576 experiments, which choice explains the most variation in the result?

Surprising answer: **scope is not the biggest main effect.** Ablation method (12.7%), corruption (12.6%) and task (11.3%) all explain more than scope's 3.5%.

Does that kill the finding? No — and understanding why teaches something real about statistics.

The scope effect is huge **conditional on** using the standard protocol (corrupt-patching with a logit difference). Under *other* ablation methods, every circuit scores near zero regardless of scope. Averaging across all methods dilutes a large effect with many null cells.

The effect lives in an **interaction**, not a main effect.

**The methodological lesson:** a robustness study that reports only main effects would conclude "scope does not matter" — which is exactly backwards. We report interaction terms and protocol-conditional effects for this reason, and we state explicitly in the write-up what we do *not* claim.

## 4.4 A second finding: the metric leaves its own range

Sufficiency is *supposed* to sit in [0, 1] and is read as "the fraction of the behaviour explained."

Across 576 measurements:
- **29.0% scored below 0**
- **8.7% scored above 1**
- **37.7% outside the interval entirely**

*(An earlier draft of this section quoted 22.6%, computed against a stale
version of the grid. The figures above are from the final 576-cell run and are
the ones in the paper.)*

Below zero means keeping *only* the circuit did worse than ablating everything. The number cannot be read as a fraction of anything.

Worse: on IOI the name movers score **+1.07 under one standard corruption and −1.30 under another**. Any summary that averages over corruptions reports approximately **zero** — "the circuit does nothing" — hiding both findings.

**We made exactly this mistake ourselves** in an early summary and in our own table-generating code. Both are fixed, and it became a section of the paper.

## 4.5 The reproducibility bug — the most important practical lesson

While chasing why one logged result would not reproduce, we tested something most people never test.

**Three separate Python processes. Identical code, identical seed, identical prompts. On Apple-Silicon MPS (the Mac GPU backend):**

```
Run 1:  L9H9,  L0MLP,  L9H6,  L10H0,  ...
Run 2:  L0MLP, L4MLP,  L7H9,  L6H9,   ...
Run 3:  L8MLP, L11H10, L7H3,  L10MLP, ...
```

Three completely different answers. **On CPU: identical every time.**

Backward passes (gradients) on MPS are **not reproducible across processes**.

**Why this is so dangerous:** within a single process it *is* deterministic. Rerun the cell — same answer. Rerun the function — same answer. Compare two circuits — consistent. Every check you would naturally perform passes. It only shows up when someone reproduces your result **in a fresh process** — which is to say, when someone else tries to reproduce your paper.

**Scope of the damage:**

| Result type | Status |
|---|---|
| Forward-only (faithfulness, ablation, exact patching) | **Safe** — bit-identical across processes and between MPS and CPU |
| **The main scope finding** | **Safe** — it is forward-pass only by construction |
| Gradient-based (attribution, EAP-IG, edges) | **Affected** |
| Anything *seeded* by a gradient ranking (the greedy search) | **Affected** |

We added `determinism.py`, which guards every gradient entry point, warns by default, raises for experiment runners, and names the fix in the message. All gradient experiments now default to CPU — which costs only 1.3× the time. A number nobody can reproduce is not worth a 30% speed-up.

**This is itself a finding worth publishing** in a reproducibility venue: gradient-based circuit discovery on a common consumer setup silently produces unreproducible results, and every within-session check misses it.

## 4.6 Two of my own explanations were wrong

This deserves its own section, because it is the most honest thing in the project.

Our search experiment showed greedy search losing badly to a top-k baseline. I explained it twice, confidently, and was wrong both times:

**Wrong explanation #1:** "Attribution patching systematically under-ranks MLPs."
**Refuted by measurement.** EAP-IG tracks exact patching at r = 0.72–0.97 on MLPs and picks the same MLP share of the top-10.

**Wrong explanation #2:** "The seed ranking excluded L0MLP, so greedy never considered it."
**Refuted.** L0MLP ranked 0th or 1st in every reproduction.

**The actual cause:** the search process had drawn a corrupted ranking from the non-deterministic backend.

Both explanations are recorded as withdrawn in the research notes. The reason this belongs in the document rather than being quietly deleted: *the difference between research and storytelling is whether you test the explanation you find satisfying.*

## 4.7 A real finding that survived: sufficiency is not submodular

Along the way we measured something genuinely useful about the *objective*.

Greedy search works by repeatedly adding whichever single component gives the biggest improvement. That strategy has mathematical guarantees **if** the objective is *submodular* — meaning marginal gains shrink as the set grows.

Measured on IOI:

| Circuit | Sufficiency |
|---|---|
| `{L0MLP}` alone | 0.0000 |
| `{L9H9}` alone | 0.0046 |
| **`{L0MLP, L9H9}` together** | **0.3702** |

A synergy of **+0.37**. Two components each worth nothing alone are worth a great deal together.

Circuit sufficiency is **not submodular** — it is the opposite in places. Components are *complementary*. Any procedure that ranks or adds components by individual marginal value is working against the structure of the problem.

That is a real constraint on greedy circuit search, independent of any bug.

> **Source (background):** Nemhauser, Wolsey, Fisher (1978) — the classic result that greedy achieves a (1 − 1/e) approximation *for submodular functions*. The guarantee does not apply here.

## 4.8 Part B: refuted, then un-refuted by a hardware bug

This section is kept in its original shape because the sequence is the lesson.

We predicted greedy faithfulness-guided search would beat top-k selection. The
first run said otherwise: **19 significant wins, 16 significant losses, 20 not
significant**. That was written up as a refutation of our own hypothesis, which
felt like the honest thing to do.

It was wrong. That run executed on the Apple MPS backend, where gradients are
not reproducible *across processes*. Re-running the identical script — same
seeds, same data, same model — on CPU gives **34 significant wins, 4 losses, 24
not significant** out of 62 comparisons. On IOI at k=10, greedy reaches 0.998
against 0.737 for top-k-exact.

The CPU result includes significant losses as well as wins. The
`greedy_exact` control holds the search procedure fixed while changing its
candidate ranking. The two search paths coincide for greater-than in this
run. For IOI, EAP-IG-seeded search scores higher than exact-seeded search
at sizes four through ten. These observations describe the tested tasks and
settings.
[Search paths and corrected tests](../RESEARCH.md#b-faithfulness-guided-search)

---

# Part 5: Evidence and open questions

The scope effect appears across three controlled tasks and persists when
MLP0 is held fixed. The archived artifacts expose the configuration, summary
statistics, and comparison outcomes for replay. The model comparison covers
two small base models, the edge analysis draws candidates from these same
tasks, and the MIB exports await a score from the official harness. The agent
pilot has one scored condition.
[Research evidence](../RESEARCH.md)

---

# Part 5.5: The objections you will face, and the answers

This is the section to read before any review, viva, or submission. Each of
these *will* be raised. None of them is fatal, but each needs a prepared answer.

## Objection 1: "GPT-2 small is tiny. It is undertrained and gives wrong
## answers. Why should any of this generalise to real models?"

**This is the objection you will hear most, and it has a strong answer.**

**First — separate two different claims.** There is a big difference between:

- *"GPT-2 computes IOI using these components"* — a claim **about the model**. Scale absolutely matters for this.
- *"The way the field measures circuit claims has a hidden degree of freedom that changes the answer"* — a claim **about the measurement method**.

Our finding is the second kind. We are not describing GPT-2's algorithm. We are describing what happens when you apply a standard evaluation procedure, and that procedure is applied identically at every scale. The arithmetic of "keep the circuit, ablate everything else" does not become better-defined when the model gets bigger.

**Second — the model is not giving wrong answers on our tasks.** This is worth being emphatic about, because it is a factual correction, not a defence. Our viability screening measures it directly:

| Task | Accuracy | Clean–corrupt separation |
|---|---|---|
| IOI | 1.00 | +7.37 |
| Greater-than | 1.00 | +5.62 |
| Acronym | 1.00 | +18.32 |

GPT-2 small performs all three tasks **perfectly** on our prompt distributions. We deliberately screen for this and we **deleted a task** (attribute binding) precisely because the model scored 0.50 on it. The whole point of the screening layer is that we never measure a circuit for a behaviour the model cannot do. If a reviewer implies the model is failing the task, the screening table is the answer.

**Third — GPT-2 small is the field's standard testbed, and that cuts in our favour.** Every piece of work we engage with was done on it:

- Wang et al. (2022) — the IOI circuit
- Hanna et al. (2023) — greater-than
- Conmy et al. (2023) — ACDC
- Syed et al. (2023) — attribution patching
- Miller et al. (2024) — the faithfulness stress test we extend

If GPT-2 small is too small to support our conclusion, it is too small to support **the results we are critiquing**. A reviewer cannot accept the IOI circuit as established and reject a methodological critique of it on scale grounds. This is a strong rhetorical position: we are on exactly the same footing as the literature.

**Scale remains open.** The project reports measurements for two models at
the 100M-parameter scale. Parameter counts alone do not predict the magnitude
of an intervention effect.

**Pythia-160M** adds a second model family within the same hardware budget.
Its median effect is smaller in the matched comparisons.

## Objection 2: "These tasks are toy problems."

Partly true, and the honest answer is: **they are the tasks the field uses.** IOI and greater-than have published reference circuits. The acronym experiment uses a circuit discovered by EAP-IG. Using them is what makes our result comparable to prior work rather than incommensurable with it.

The stronger version of the answer: we use **three tasks with genuinely different mechanisms** (information movement, numeric comparison, sub-token extraction). A methodological problem that shows up identically across all three is not a property of any one toy task.

## Objection 3: "You only tested one model."

Partly addressed by Pythia-160M, but still a limitation: two small models do not
establish generality. State that directly in Limitations.

## Objection 4: "Your circuits are node-level. The field does edges now."

Fair, and we have built edge-level attribution (`analysis/edges.py`) to address it. The argument to make: the scope question becomes *sharper* at edge level, not weaker. An edge-level circuit that omits `MLP8 → L9H9` is making a testable claim that the path carries nothing — which is stronger than a node-level circuit that simply never mentions MLPs.

We should not *assert* that without evidence, which is why the edge experiment explicitly tests it rather than assuming it.

## Objection 5: "MLP0 is part of the embedding — your effect is trivial."

Answered in Part 4.2. The short form: **we tested it, and the effect survives excluding MLP0** (1.071 → 0.565 on IOI). Report the all-but-MLP0 number as the headline and this objection is pre-empted.

## Objection 6: "If this were real, someone would have noticed."

The best answer is the variance decomposition in Part 4.3: the effect is invisible to the standard analysis because it lives in an *interaction* rather than a main effect. A robustness study that reports main effects concludes scope does not matter.

The second answer is sociological and also true: the head-only convention is self-concealing. **A pipeline that never ranks MLPs cannot notice that its treatment of MLPs is wrong.** If your tooling only enumerates attention heads, "should MLPs be ablated?" is not a question the tooling can pose.

## Objection 7: "Is the reproducibility bug just a bug in your setup?"

The failure was observed in this project’s PyTorch MPS setup. Three fresh
processes returned different gradient-based rankings. The CPU replay recovered
stable rankings on that workload.

We also show the boundary precisely: forward-only results are bit-identical, so we can say exactly which of our own results are affected and which are not. That precision is what makes it a finding rather than an excuse.

# Part 6: What is left

In dependency order:

1. **Finish the CPU re-runs** — attribution quality, edges, search-with-control, full grid *(running now)*
2. **Broader model coverage** — beyond GPT-2 small and Pythia-160M
3. **Edge-level at scale** — tests whether the scope argument sharpens or weakens at edge granularity
4. **Part C agent runs** — needs an `ANTHROPIC_API_KEY`
5. **MIB benchmark** — an externally comparable number
6. **Write the paper** — the skeleton and auto-generated tables are ready; the prose is not

---

# Part 7: Glossary

| Term | Meaning |
|---|---|
| **Ablation** | Removing a component to see what breaks |
| **Ablation scope** | *Which* components count as removable — the project's main finding |
| **Attention head** | Moves information between positions |
| **Attribution patching / EAP** | Fast gradient approximation of patching |
| **Circuit** | A claimed set of components implementing a behaviour |
| **Corruption** | How the "corrupt" prompt is built (swap names, replace a year, etc.) |
| **EAP-IG** | Attribution patching with integrated gradients |
| **Faithfulness** | How well a circuit actually explains the behaviour |
| **IOI** | Indirect Object Identification — the field's benchmark task |
| **Logit** | A raw output score, one per vocabulary token |
| **Logit difference** | `logit(correct) − logit(wrong)` — the behavioural metric |
| **MLP** | Feed-forward network; processes at one position |
| **Necessity** | Does the behaviour die without the circuit? |
| **Patching** | Overwriting one component's activation from another run |
| **Residual stream** | The additive "conveyor belt" every component reads and writes |
| **SAE** | Sparse autoencoder — decomposes activations into interpretable features |
| **Submodular** | Diminishing marginal returns; greedy search assumes it, and sufficiency violates it |
| **Sufficiency** | Is the circuit alone enough to produce the behaviour? |
| **Superposition** | More concepts than dimensions, packed with interference |
| **Token** | The unit a model reads — roughly a word or word-piece |

---

# Part 8: Reading list

**Start here** (in this order):

1. Elhage et al. (2021), *A Mathematical Framework for Transformer Circuits*, Anthropic — the mental model the entire field uses
2. Wang et al. (2022), *Interpretability in the Wild* (IOI), arXiv:2211.00593 — the circuit we argue with
3. Miller, Chughtai, Saunders (2024), *Transformer Circuit Faithfulness Metrics are not Robust*, arXiv:2407.08734 — the closest prior work to our Part A

**Methods:**

4. Meng et al. (2022), *Locating and Editing Factual Associations in GPT* (ROME), arXiv:2202.05262
5. Conmy et al. (2023), *Towards Automated Circuit Discovery* (ACDC), arXiv:2304.14997
6. Syed, Rager, Conmy (2023), *Attribution Patching Outperforms Automated Circuit Discovery*, arXiv:2310.10348
7. Hanna, Pezzelle, Belinkov (2024), *Have Faith in Faithfulness* (EAP-IG), arXiv:2403.17806
8. Sundararajan et al. (2017), *Axiomatic Attribution for Deep Networks*, arXiv:1703.01365

**Tasks:**

9. Hanna, Liu, Variengien (2023), *How does GPT-2 compute greater-than?*, arXiv:2305.00586
10. Olsson et al. (2022), *In-context Learning and Induction Heads*, Anthropic

**Features and steering:**

11. Bricken et al. (2023), *Towards Monosemanticity*, Anthropic
12. Cunningham et al. (2023), *Sparse Autoencoders Find Highly Interpretable Features*, arXiv:2309.08600
13. Templeton et al. (2024), *Scaling Monosemanticity*, Anthropic

**Tooling:**

14. Nanda & Bloom, *TransformerLens* — the library this project is built on
15. nostalgebraist (2020), *interpreting GPT: the logit lens*, LessWrong

---

# Part 9: How to run everything yourself

```bash
# Setup
pip install -e ".[api,agent,dev]"
python -m pytest                       # no model download

# See a single capability
python scripts/demo_logit_lens.py
python scripts/demo_ioi_patching.py

# The research experiments
python scripts/exp_faithfulness_grid.py --quick        # the main grid
python scripts/analyse_grid.py                          # the headline analysis
python scripts/exp_scope_decomposition.py --quick       # the MLP0 control
python scripts/exp_circuit_search.py --quick            # greedy vs top-k
python scripts/exp_attribution_quality.py --quick       # attribution vs exact
python scripts/exp_edge_circuits.py --quick             # edge-level

# The web app
uvicorn glassbox.api.app:app --port 8000
cd frontend && npm ci && npm run dev
```

Add `--device cpu` to any gradient-based experiment when the number needs to be reproducible elsewhere. That is now the default.

---

*Glass Box — Anatomy of a Thought. Final-year B.E./B.Tech Computer Science Engineering capstone.*
