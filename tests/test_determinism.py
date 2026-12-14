"""Tests for the reproducibility guard.

These do not test that MPS is non-deterministic — that is a property of the
backend, established empirically (three processes, three different rankings)
and recorded in ``determinism.py``. They test that the guard *fires*, because a
guard that silently fails to warn is worse than no guard: it converts a loud
problem into a false sense of safety.
"""

from __future__ import annotations

import warnings

import pytest

from glassbox.analysis import determinism
from glassbox.analysis.determinism import (
    ENV_OPT_OUT,
    NondeterministicBackendError,
    check_gradient_determinism,
    reproducible_device,
)


class FakeSession:
    def __init__(self, device: str):
        self.device = device


@pytest.fixture(autouse=True)
def _reset_warned_flag(monkeypatch):
    """The guard warns once per process; tests need it re-armed each time."""
    monkeypatch.setattr(determinism, "_warned", False)
    monkeypatch.delenv(ENV_OPT_OUT, raising=False)


class TestGuardFires:
    def test_warns_on_mps(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_gradient_determinism(FakeSession("mps"))
        assert any("not reproducible" in str(w.message) for w in caught)

    def test_message_names_the_fix(self):
        """A warning that does not say what to do gets ignored."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_gradient_determinism(FakeSession("mps"))
        text = str(caught[0].message)
        assert "device='cpu'" in text
        assert "Forward-only" in text  # says what is *not* affected

    def test_strict_mode_raises(self):
        """Experiment runners that produce reported numbers should hard-fail."""
        with pytest.raises(NondeterministicBackendError, match="not reproducible"):
            check_gradient_determinism(FakeSession("mps"), strict=True)

    def test_matches_device_substring(self):
        """TransformerLens reports devices like 'mps:0', not bare 'mps'."""
        with pytest.raises(NondeterministicBackendError):
            check_gradient_determinism(FakeSession("mps:0"), strict=True)


class TestGuardStaysQuiet:
    def test_silent_on_cpu(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_gradient_determinism(FakeSession("cpu"))
        assert not caught

    def test_silent_on_cuda(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_gradient_determinism(FakeSession("cuda:0"))
        assert not caught

    def test_cpu_never_raises_even_in_strict_mode(self):
        check_gradient_determinism(FakeSession("cpu"), strict=True)

    def test_warns_only_once_per_process(self):
        """An experiment loop must not emit thousands of identical warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(5):
                check_gradient_determinism(FakeSession("mps"))
        assert len(caught) == 1

    def test_env_opt_out_silences_it(self, monkeypatch):
        monkeypatch.setenv(ENV_OPT_OUT, "1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_gradient_determinism(FakeSession("mps"))
        assert not caught

    def test_env_opt_out_also_disarms_strict(self, monkeypatch):
        """An explicit opt-out must be honoured, or people will patch it out."""
        monkeypatch.setenv(ENV_OPT_OUT, "1")
        check_gradient_determinism(FakeSession("mps"), strict=True)


class TestReproducibleDevice:
    def test_defaults_to_cpu(self):
        """A number nobody else can reproduce is not worth the speed-up."""
        assert reproducible_device() == "cpu"

    def test_respects_an_explicit_choice(self):
        assert reproducible_device("cuda") == "cuda"
