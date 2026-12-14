"""Analysis layer — the interpretability operations of Glass Box.

Each module here takes a :class:`glassbox.session.Session` and reads (or edits)
the model's internals to answer one interpretability question:

* ``logit_lens`` — what does the model "believe" at each layer?
* ``patching``   — which components *cause* a behaviour? (activation patching)
* ``ablation``   — what breaks if we remove a component?
* ``faithfulness`` — how much of a behaviour does a proposed circuit explain?
* ``sae``        — what human-readable concepts are active right now?
* ``steering``   — what happens if we amplify a concept?
* ``eap``        — automatically discover the circuit for a behaviour.
* ``attribution`` — trace one generated token to the parts responsible.
* ``components`` — what a circuit is made of (heads and MLPs) and how one is
  "removed"; every causal experiment goes through its ``Ablator``.
* ``stats``      — paired tests, multiple-comparison correction, and the
  variance decomposition that says *which* experimenter choice moved a result.
"""

from glassbox.analysis.components import (
    ABLATIONS,
    Ablator,
    Component,
    all_components,
    head,
    label,
    mlp,
    parse_components,
)
from glassbox.analysis.logit_lens import logit_lens
from glassbox.analysis.patching import (
    activation_patching_heads,
    activation_patching_resid,
    exact_patching_components,
)
from glassbox.analysis.ablation import ablate_heads
from glassbox.analysis.faithfulness import (
    batch_circuit_faithfulness,
    circuit_faithfulness,
)
from glassbox.analysis.sae import SAEBank, decompose
from glassbox.analysis.steering import steer
from glassbox.analysis.eap import (
    attribution_patching_components,
    attribution_patching_heads,
    attribution_patching_heads_ig,
)
from glassbox.analysis.attribution import explain_token
from glassbox.analysis.search import (
    eap_head_ranking,
    greedy_circuit_search,
    topk_path,
)
from glassbox.analysis.stats import (
    conditional_effect,
    holm_bonferroni,
    paired_bootstrap,
    variance_decomposition,
)

__all__ = [
    # components — the vocabulary every other module speaks
    "ABLATIONS",
    "Ablator",
    "Component",
    "all_components",
    "head",
    "mlp",
    "label",
    "parse_components",
    # operations
    "logit_lens",
    "activation_patching_heads",
    "activation_patching_resid",
    "ablate_heads",
    "circuit_faithfulness",
    "batch_circuit_faithfulness",
    "SAEBank",
    "decompose",
    "steer",
    "attribution_patching_heads",
    "attribution_patching_heads_ig",
    "attribution_patching_components",
    "exact_patching_components",
    "explain_token",
    "eap_head_ranking",
    "greedy_circuit_search",
    "topk_path",
    # statistics
    "paired_bootstrap",
    "holm_bonferroni",
    "variance_decomposition",
    "conditional_effect",
]
