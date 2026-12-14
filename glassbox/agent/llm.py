"""Which language model drives the investigation, and how it is chosen.

Part C asks whether an LLM agent making the experimenter's choices does any
better than the automated baselines. That question is about *an* agent, not
about one vendor, and pinning the harness to a single API would have made the
result impossible to reproduce for anyone without that vendor's billing set up.
So the provider is resolved at run time from whichever key is present.

This is not only a convenience. A reviewer's first question about Part C is
"would this hold with a different model?", and a harness that can only run one
model cannot answer it. Being able to run the same protocol across providers is
part of the experiment, not packaging around it.

Reporting obligation: the model is not a free variable to be omitted. Every
Part C number must name the model that produced it, because a frontier model
and a free-tier model are not interchangeable evidence about "what an LLM agent
can find". :func:`describe` exists so the runner can put that string in the
output JSON without the caller having to remember.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = ["Provider", "PROVIDERS", "resolve_provider", "build_llm", "describe"]

# Retries on transient API failures, backed off by the SDK. Six is chosen for
# free tiers whose per-minute window is ~60s: it rides out one window rather
# than losing an episode's accumulated measurements to a single 429.
RETRIES = 6


@dataclass(frozen=True)
class Provider:
    """One way to reach a tool-calling chat model.

    Attributes:
        name: The key used by ``--provider`` and by ``AgentConfig.provider``.
        env: Environment variable holding the API key.
        default_model: Model used when the caller does not name one.
        module: Import path of the LangChain integration package.
        pip: What to install if that import fails.
        free: Whether a no-cost tier exists that can actually run this
            experiment. Used only to write a helpful error message.
        signup: Where a key comes from, for the same error message.
    """

    name: str
    env: str
    default_model: str
    module: str
    pip: str
    free: bool
    signup: str


# Ordered by preference when auto-detecting. Anthropic first because it is what
# the protocol was developed against and what the paper's numbers should ideally
# come from; the free tiers follow so the experiment is runnable without a card.
PROVIDERS: tuple[Provider, ...] = (
    Provider(
        name="anthropic",
        env="ANTHROPIC_API_KEY",
        default_model="claude-opus-5",
        module="langchain_anthropic",
        pip="langchain-anthropic>=1.0",
        free=False,
        signup="https://console.anthropic.com/settings/keys",
    ),
    Provider(
        name="google",
        env="GOOGLE_API_KEY",
        # Google retires model IDs for new keys without warning — gemini-2.5-flash
        # already 404s ("no longer available to new users"). Verified against the
        # live model list, and verified to emit tool calls, which most of the
        # catalogue (image, tts, embedding variants) does not.
        default_model="gemini-3.6-flash",
        module="langchain_google_genai",
        pip="langchain-google-genai>=2.0",
        free=True,
        signup="https://aistudio.google.com/apikey",
    ),
    Provider(
        name="groq",
        env="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
        module="langchain_groq",
        pip="langchain-groq>=0.2",
        free=True,
        signup="https://console.groq.com/keys",
    ),
    Provider(
        name="openrouter",
        env="OPENROUTER_API_KEY",
        # OpenRouter exposes an OpenAI-compatible endpoint, so the OpenAI
        # integration drives it with a different base_url.
        default_model="google/gemini-2.0-flash-exp:free",
        module="langchain_openai",
        pip="langchain-openai>=0.2",
        free=True,
        signup="https://openrouter.ai/keys",
    ),
)

BY_NAME = {p.name: p for p in PROVIDERS}


def resolve_provider(name: str = "auto") -> Provider:
    """Pick a provider by name, or by which key is actually set.

    Raises:
        RuntimeError: If nothing is usable, with the free options spelled out.
            A bare ``KeyError`` here would send someone reading the traceback
            rather than the one line they need.
    """
    if name != "auto":
        if name not in BY_NAME:
            raise RuntimeError(
                f"Unknown provider {name!r}. Choose one of: "
                + ", ".join(BY_NAME) + ", or 'auto'."
            )
        provider = BY_NAME[name]
        if not os.environ.get(provider.env):
            raise RuntimeError(
                f"Provider {name!r} needs {provider.env}, which is not set.\n"
                f"Get a key at {provider.signup}"
                + (" (free tier)" if provider.free else "")
                + f", then:\n    export {provider.env}=..."
            )
        return provider

    for provider in PROVIDERS:
        if os.environ.get(provider.env):
            return provider

    free = [p for p in PROVIDERS if p.free]
    lines = [
        "No LLM API key found, so the agent cannot run.",
        "Everything else in this project runs without one.",
        "",
        "Free options — any of these is enough:",
    ]
    lines += [f"  {p.name:<11} export {p.env}=...   {p.signup}" for p in free]
    lines += [
        "",
        "Then re-run. Pick explicitly with --provider if several keys are set.",
    ]
    raise RuntimeError("\n".join(lines))


def build_llm(provider: Provider, model: str | None = None, *, max_tokens: int = 8000):
    """Construct a tool-calling chat model for ``provider``.

    ``max_tokens`` is generous because reasoning models count thinking against
    the same budget as the reply, and a tight cap truncates a turn mid-tool-call
    — which shows up much later as an agent that mysteriously stops measuring.
    """
    model = model or provider.default_model
    try:
        mod = __import__(provider.module, fromlist=["_"])
    except ImportError as e:  # pragma: no cover - dependency guidance
        raise ImportError(
            f"Provider {provider.name!r} needs its LangChain integration:\n"
            f"    pip install '{provider.pip}'"
        ) from e

    # Free tiers rate-limit per minute as well as per day, and a 429 partway
    # through an episode throws away every measurement the agent has already
    # paid for. Retrying with backoff turns a transient limit into a pause;
    # only the per-day cap is genuinely fatal, and that one no retry can fix.
    if provider.name == "anthropic":
        return mod.ChatAnthropic(model=model, max_tokens=max_tokens, max_retries=RETRIES)
    if provider.name == "google":
        return mod.ChatGoogleGenerativeAI(
            model=model, max_output_tokens=max_tokens, max_retries=RETRIES
        )
    if provider.name == "groq":
        return mod.ChatGroq(model=model, max_tokens=max_tokens, max_retries=RETRIES)
    if provider.name == "openrouter":
        return mod.ChatOpenAI(
            model=model,
            max_tokens=max_tokens,
            max_retries=RETRIES,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ[provider.env],
        )
    raise RuntimeError(f"No constructor wired for provider {provider.name!r}")


def describe(provider: Provider, model: str | None = None) -> str:
    """``provider/model`` — what goes in the results JSON and the paper."""
    return f"{provider.name}/{model or provider.default_model}"
