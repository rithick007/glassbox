# Baselines and related work

What this paper is measured against, where each piece is actually published,
and what it means for an IEEE submission.

Every entry here was checked against the source (abstract plus the relevant
section) rather than recalled. Where a claim about another paper appears in
`body.tex`, it is a claim we verified; the related-work paragraph in the
Background section says precisely what each neighbouring paper does and does
not do, because "no one has done this" is the sentence a reviewer attacks
first.

---

## The honest headline about venues

**Mechanistic interpretability of language-model circuits is not an IEEE
literature.** The work this paper stands on is published at ICLR, NeurIPS,
ICML, COLM, and ACL/EMNLP workshops. Searching IEEE Xplore for our actual
baselines returns nothing, because they are not there.

That is not a problem to hide — it is a fact to state in the related-work
section. But it has two practical consequences:

1. **If the capstone requires an IEEE-formatted paper**, format is the only
   thing that changes. `paper/paper_ieee.tex` builds the identical prose in
   IEEEtran two-column. The bibliography is what it is; citing ICLR and NeurIPS
   papers in an IEEE submission is normal and correct.
2. **If the capstone requires an IEEE *venue***, the citation profile will look
   unusual to an IEEE reviewer unless we also engage the IEEE-published
   adjacent literature. Section 3 below lists what to add and why.

---

## 1. Direct baselines — the work we measure against

These are the papers whose methods we reimplement, whose numbers we reproduce,
or whose claims we test. All are cited in `references.bib`.

| Key | Paper | Venue | What we take from it | How we differ |
|---|---|---|---|---|
| `wang2022` | Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small* | ICLR 2023 (arXiv 2211.00593) | The IOI task, the canonical circuit (L9H9, L9H6, L10H0 name movers), and the faithfulness framing | We show their circuit scores 1.071 or 0.012 on their own task depending on ablation scope. Note their published circuit **does contain MLPs** — the head-only convention is downstream practice, not their claim |
| `conmy2023` | Conmy et al., *Towards Automated Circuit Discovery for Mechanistic Interpretability* | NeurIPS 2023 (arXiv 2304.14997) | ACDC, and the sufficiency/necessity definitions we normalise | We hold their scoring fixed and vary only the ablatable set |
| `miller2024` | Miller, Chughtai & Saunders, *Transformer Circuit Faithfulness Metrics Are Not Robust* | COLM 2024 (arXiv 2407.08734) | **The closest prior work.** Their six-tuple of design choices; their Table 2 showing seven published analyses disagree on granularity | They *name* the granularity axis and show the field is split on it; they do not isolate it. Their experiments move several dimensions together and headline the ablation value and node-vs-edge. We run the controlled comparison |
| `syed2023` | Syed, Rager & Conmy, *Attribution Patching Outperforms Automated Circuit Discovery* | arXiv 2310.10348 / BlackboxNLP | Plain EAP, our attribution baseline | We show plain EAP ranks MLPs at chance on IOI (r = −0.04) while its aggregate correlation stays positive (r = 0.16) |
| `hanna2024` | Hanna, Pezzelle & Belinkov, *Have Faith in Faithfulness* | COLM 2024 (arXiv 2403.17806) | EAP-IG, which we use to seed circuit search | We show EAP-IG repairs the MLP ranking (r = 0.72–0.97) and quantify what that repair buys downstream |
| `hanna2023` | Hanna, Liu & Variengien, *How Does GPT-2 Compute Greater-than?* | NeurIPS 2023 (arXiv 2305.00586) | The greater-than task and its circuit | We use a two-token readout rather than their set-based probability difference; stated in Limitations so the numbers are not misread as comparable |
| `garciacarrasco2024` | García-Carrasco, Maté & Trujillo, *How Does GPT-2 Predict Acronyms?* | AISTATS 2024 (arXiv 2405.04156) | The acronym task | No published head-level reference circuit, so we report discovered and scope-decomposed results only |
| `mueller2025` | Mueller et al., *MIB: A Mechanistic Interpretability Benchmark* | ICML 2025 (arXiv 2504.13151) | The external comparability standard | **Not yet run.** Listed in Limitations. This is the most valuable remaining external validation |
| `nemhauser1978` | Nemhauser, Wolsey & Fisher, *An Analysis of Approximations for Maximizing Submodular Set Functions—I* | Mathematical Programming 14(1) | The greedy approximation guarantee | Cited to say the guarantee does **not** apply: sufficiency is superadditive, visible in our own Table (every singleton ≈ 0.001, a triple ≈ 0.47) |
| `nanda2022` | Nanda & Bloom, *TransformerLens* | Software | The hook infrastructure the engine is built on | — |

## 2. Concurrent work (2026) — checked for scoop, none found

Found during a novelty check in July 2026. Each was read before being cited,
and each is now addressed explicitly in the Background section.

| Key | Paper | What it claims | Why it does not subsume us |
|---|---|---|---|
| `bayatmakou2026` | Bayat Makou, Niu, Dutta & Gurevych, *Many Circuits, One Mechanism* (arXiv 2606.06267) | "Phantom specialisation": structurally different circuits implement identical computations; source-level evaluation inflates faithfulness relative to edge-level | About the **granularity at which the score is computed**. Ours is about **which components the score may ablate**. Our §edges shows the two compose — our effect survives at the edge level |
| `quirke2026` | Quirke, *Ablation-Reversible Heads Don't Transfer* (arXiv 2606.08292) | Heads passing necessity, linear-encoding and post-ablation-recovery checks fail to transfer under matched controls | Head-only analysis throughout — which is the convention we argue is doing unacknowledged work. Complementary evidence, not competing |
| `khan2026` | Khan, Kohli, Yao, Sun & Yao, *Can Language Model Agents be Helpful Circuit Explainers?* (arXiv 2606.24026) | Benchmarks LM agents explaining already-discovered circuits; reliable validation is the binding constraint | Explains circuits others found. Our Part C has the agent **discover** and is graded on held-out measured faithfulness — their conclusion is our design rationale |

## 3. IEEE-published adjacent work

If the target is an IEEE venue, these are the IEEE-indexed papers worth
engaging. They are not baselines for our result — none of them evaluates
circuit faithfulness — but they connect our work to what an IEEE reviewer will
have read.

| Key | Paper | Venue | Why cite it |
|---|---|---|---|
| `aflalo2022` | Aflalo et al., *VL-InterpreT: An Interactive Visualization Tool for Interpreting Vision-Language Transformers* | IEEE/CVF CVPR 2022, Demo Track (Best Demo Award) | **The precedent for Paper 2.** An interactive transformer-interpretability tool published and awarded at an IEEE/CVF venue. Cited in our Reproducibility section |

Also worth surveying before an IEEE submission (not yet in the bib, since we do
not currently make claims that rest on them):

- **GMAR: Gradient-Driven Multi-Head Attention Rollout** (IEEE conference,
  2025) — head-importance scoring for vision transformers. Adjacent method,
  different modality and no causal ablation.
- IEEE Access / IEEE conference XAI-for-LLM surveys (2024–2025) — these are
  the IEEE literature's version of "explainability for language models". They
  are about post-hoc and self-explanation methods, not mechanistic circuits.
  Useful for one framing paragraph distinguishing mechanistic interpretability
  from feature-attribution XAI, which an IEEE audience will otherwise conflate.

## 4. Candidate venues

**Paper 1 (this one — the scope result).** Best fit is
**BlackboxNLP**, specifically its reproducibility-and-reliability track: the
result is a negative/methodological finding about how the field measures
things, and §9 (non-deterministic MPS gradients) is squarely on that track's
topic. Non-IEEE.

If an IEEE venue is required:
- **IEEE Access** — fast, indexed, broad scope, accepts methodological and
  reproducibility work. The most realistic IEEE route.
- **IJCNN** (IEEE) — neural-network methods, annual, accepts analysis papers.
- **IEEE Transactions on Artificial Intelligence** — better fit than TNNLS for
  an interpretability-methodology paper.

**Paper 2 (the system demo).** This is the one that fits IEEE naturally, and
`aflalo2022` is the direct precedent: an interactive interpretability tool,
demo track, IEEE/CVF. IEEE VIS and IEEE Transactions on Visualization and
Computer Graphics (TVCG) are also plausible, since the contribution is partly a
visualisation one.

## 5. What is still missing

- **MIB has not been run.** It is the one number that would make our circuits
  comparable to other systems. Declared in Limitations.
- **Limited model scale.** The direction is reproduced on Pythia-160M, but two
  small models do not establish broad architectural generality.
- **Part C has only an n=1 pilot.** A full, multi-seed run needs approved API
  quota/cost. If it does not land, cut the section rather than weaken it.
