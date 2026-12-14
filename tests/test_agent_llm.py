"""Provider resolution for the agent's LLM.

This is the part of the agent layer most likely to fail in someone else's
hands, and the only part that can fail before any model is loaded. It is also
the only part testable without an API key, a network, or GPT-2 — so it is worth
testing properly rather than leaving to the first person who tries to reproduce
Part C.

The tests below assert behaviour a reproducer depends on: that auto-detection
follows a stated order, that naming a provider without its key fails with an
actionable message rather than a KeyError, and that the run is labelled with
the model that produced it.
"""

from __future__ import annotations

import pytest

from glassbox.agent.llm import (
    PROVIDERS,
    describe,
    resolve_provider,
)

ALL_ENV = [p.env for p in PROVIDERS]


@pytest.fixture(autouse=True)
def _no_ambient_keys(monkeypatch):
    """Run every test against a clean environment.

    Without this, the suite passes or fails depending on whose laptop it runs
    on — which is exactly the class of bug this project keeps finding in
    other people's experiments.
    """
    for env in ALL_ENV:
        monkeypatch.delenv(env, raising=False)


def test_auto_finds_the_only_key_set(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert resolve_provider("auto").name == "groq"


def test_auto_prefers_earlier_providers_when_several_keys_exist(monkeypatch):
    # The order in PROVIDERS is a decision, not an accident: the protocol was
    # developed against Anthropic, so a machine with several keys should not
    # silently switch models between runs.
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "y")
    assert resolve_provider("auto").name == "anthropic"


def test_auto_without_any_key_names_the_free_options():
    with pytest.raises(RuntimeError) as e:
        resolve_provider("auto")
    msg = str(e.value)
    # The message is the whole point of the error, so assert on its content.
    for provider in (p for p in PROVIDERS if p.free):
        assert provider.env in msg
        assert provider.signup in msg
    assert "Everything else in this project runs without one." in msg


def test_explicit_provider_without_its_key_says_which_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "x")  # a *different* key is set
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        resolve_provider("google")


def test_unknown_provider_lists_the_valid_ones():
    with pytest.raises(RuntimeError) as e:
        resolve_provider("gpt5-turbo-max")
    assert "openrouter" in str(e.value)


def test_explicit_provider_wins_over_auto_detection(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("GOOGLE_API_KEY", "y")
    assert resolve_provider("google").name == "google"


@pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.name)
def test_every_provider_has_a_free_or_signup_route(provider):
    assert provider.signup.startswith("https://")
    assert provider.default_model
    assert provider.env.endswith("_API_KEY")


def test_describe_includes_the_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    p = resolve_provider("google")
    assert describe(p) == "google/gemini-3.6-flash"
    assert describe(p, "gemini-2.5-pro") == "google/gemini-2.5-pro"


def test_agent_config_defaults_to_auto():
    from glassbox.agent.state import AgentConfig

    cfg = AgentConfig()
    assert cfg.provider == "auto"
    # None, not a hardcoded model name: the provider supplies its own default,
    # so a config written for one provider does not silently request a model
    # another provider has never heard of.
    assert cfg.model is None
