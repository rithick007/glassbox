"""The Session — the backbone every analysis module shares.

Why this exists
---------------
On an 8 GB machine the single most expensive thing we do is *load the model*.
GPT-2 small is ~500 MB of weights; we never want to load it twice. So Glass Box
funnels everything through one ``Session`` object: it owns the loaded
``HookedTransformer``, and every interpretability operation (logit lens,
patching, ablation, SAEs, steering, attribution) reads from that single model.

The Session also gives us two things every module needs over and over:

  1. **Tokenisation helpers** — turn a prompt into tokens, tokens into strings,
     and a word like " Mary" into the single token id the model uses for it.
  2. **A small, bounded activation cache** — ``run_with_cache`` is how we read a
     model's internals, but re-running it for the same prompt is wasteful. We
     memoise the last few results, capped so we never blow the memory budget.

Mental model
------------
A transformer reads a sequence of tokens and, at every position, maintains a
vector called the **residual stream** (size ``d_model`` = 768 for GPT-2 small).
Each layer *reads* from the residual stream, computes something (attention, then
an MLP), and *adds* its result back. The final residual stream is multiplied by
the *unembedding* matrix to produce **logits** — one score per vocabulary token.
Almost every technique in this project is a way of reading or editing that
residual stream. The Session is where we keep the handle to it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
from transformer_lens import ActivationCache, HookedTransformer

from glassbox.model.loader import load_model, model_summary


@dataclass
class TokenInfo:
    """A prompt broken into the model's tokens.

    Attributes:
        prompt: The original string.
        ids: Tensor of shape ``[1, seq]`` — the token ids fed to the model.
            A beginning-of-sequence (BOS) token is prepended by default, which
            is why ``seq`` is one longer than you might expect.
        str_tokens: The human-readable string for each token, same length as
            ``ids[0]``. Useful for labelling plots and tables.
    """

    prompt: str
    ids: torch.Tensor
    str_tokens: list[str]

    @property
    def seq_len(self) -> int:
        return self.ids.shape[1]


class Session:
    """Owns one loaded model and serves it to every analysis module.

    Typical use::

        session = Session.load("gpt2-small")
        logits, cache = session.run_with_cache("The capital of France is")
        info = session.tokenize("The capital of France is")

    The model is loaded once in ``eval`` mode; all reads happen under
    ``torch.no_grad`` unless a module explicitly needs gradients (only EAP does).
    """

    def __init__(self, model: HookedTransformer, *, cache_size: int = 3) -> None:
        self.model = model
        self.model_name: str = model.cfg.model_name
        # An ordered, bounded cache: prompt -> (logits, ActivationCache).
        # OrderedDict lets us evict the least-recently-used entry. We keep this
        # small on purpose — each entry holds every internal activation for a
        # prompt, which is the heaviest thing we hold in memory.
        self._cache: OrderedDict[str, tuple[torch.Tensor, ActivationCache]] = (
            OrderedDict()
        )
        self._cache_size = cache_size

    # -- construction ----------------------------------------------------

    @classmethod
    def load(
        cls,
        name: str = "gpt2-small",
        *,
        device: str | None = None,
        cache_size: int = 3,
    ) -> "Session":
        """Load a supported model and wrap it in a Session."""
        model = load_model(name, device=device)
        return cls(model, cache_size=cache_size)

    # -- convenience passthroughs ---------------------------------------

    @property
    def cfg(self):
        """The model's config (``n_layers``, ``n_heads``, ``d_model``, ...)."""
        return self.model.cfg

    @property
    def device(self) -> str:
        return str(self.cfg.device)

    def summary(self) -> dict:
        """Architecture summary — handy for sanity checks and the API."""
        return model_summary(self.model)

    # -- tokenisation ----------------------------------------------------

    def tokenize(self, prompt: str) -> TokenInfo:
        """Turn a prompt into ids + readable string tokens."""
        ids = self.model.to_tokens(prompt)
        str_tokens = self.model.to_str_tokens(prompt)
        return TokenInfo(prompt=prompt, ids=ids, str_tokens=str_tokens)

    def to_single_token(self, word: str) -> int:
        """Return the token id for ``word``, requiring it to be exactly one token.

        Many interpretability setups (e.g. IOI) compare two candidate answer
        words; this only works cleanly when each answer is a single token. We
        prepend a space because GPT-2's tokenizer treats " Paris" (mid-sentence)
        differently from "Paris" (start of text), and answers are mid-sentence.

        Raises:
            ValueError: if ``word`` does not map to exactly one token.
        """
        ids = self.model.to_tokens(word, prepend_bos=False)[0]
        if ids.shape[0] != 1:
            pieces = self.model.to_str_tokens(word, prepend_bos=False)
            raise ValueError(
                f"{word!r} is not a single token (got {len(pieces)}: {pieces}). "
                "Use a word that the tokenizer keeps whole, e.g. ' Paris'."
            )
        return int(ids.item())

    def str_token(self, token_id: int) -> str:
        """The readable string for a single token id."""
        return self.model.to_string(torch.tensor([token_id]))

    # -- the core read: run_with_cache -----------------------------------

    def run_with_cache(
        self, prompt: str, *, use_cache: bool = True
    ) -> tuple[torch.Tensor, ActivationCache]:
        """Run the model and capture every internal activation.

        Returns:
            ``(logits, cache)`` where ``logits`` has shape ``[1, seq, d_vocab]``
            and ``cache`` is a TransformerLens ``ActivationCache`` you can index
            by hook name, e.g. ``cache["pattern", 5]`` for layer-5 attention or
            ``cache["resid_post", 8]`` for the residual stream after layer 8.

        Results are memoised by prompt (bounded LRU) so repeated reads are free.
        """
        if use_cache and prompt in self._cache:
            self._cache.move_to_end(prompt)  # mark as most-recently-used
            return self._cache[prompt]

        tokens = self.model.to_tokens(prompt)
        with torch.no_grad():
            logits, cache = self.model.run_with_cache(tokens)

        if use_cache:
            self._cache[prompt] = (logits, cache)
            self._cache.move_to_end(prompt)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)  # evict least-recently-used

        return logits, cache

    def clear_cache(self) -> None:
        """Drop all memoised activations — call this if memory gets tight."""
        self._cache.clear()

    # -- small shared metrics --------------------------------------------

    def next_token_logits(self, prompt: str) -> torch.Tensor:
        """Logits for the token that comes *after* the prompt. Shape ``[d_vocab]``."""
        logits, _ = self.run_with_cache(prompt)
        return logits[0, -1]

    def logit_diff(
        self, prompt: str, correct: str, incorrect: str
    ) -> float:
        """The model's preference for ``correct`` over ``incorrect`` as the next token.

        This single number is the workhorse metric of causal interpretability.
        It is ``logit(correct) - logit(incorrect)`` at the final position:
        positive means the model favours the correct answer, and we measure how
        much that preference changes when we patch or ablate parts of the model.
        """
        logits = self.next_token_logits(prompt)
        c = self.to_single_token(correct)
        i = self.to_single_token(incorrect)
        return float(logits[c] - logits[i])
