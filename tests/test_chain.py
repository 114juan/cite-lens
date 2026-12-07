"""Unit tests for FallbackChain circuit-breaker routing and media error classification."""

import pytest

from cite_lens.chain import (
    ChainTier,
    FallbackChain,
    ModelError,
    ModelUnavailableError,
    classify_media_error,
)


class StubGenerator:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0

    def generate_json(self, system_prompt, user_prompt, schema, *, max_output=2048):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


def test_fallback_chain_cooldown_and_failover():
    primary = StubGenerator(error=ModelUnavailableError("503 service restarting"))
    backup = StubGenerator(response={"ok": True})
    chain = FallbackChain(
        [ChainTier("primary", primary), ChainTier("backup", backup)],
        cooldown_s=30.0,
    )

    out1 = chain.generate_json("sys", "user", {})
    assert out1 == {"ok": True}
    assert chain.last_model_used == "backup"
    assert primary.calls == 1

    # Second call skips primary immediately due to active cooldown
    out2 = chain.generate_json("sys", "user", {})
    assert out2 == {"ok": True}
    assert primary.calls == 1
    report = chain.usage_report()
    assert report["primary"] == {"calls": 0, "failures": 1, "skips": 1}
    assert report["backup"] == {"calls": 2, "failures": 0, "skips": 0}


def test_fallback_chain_respects_budget_and_availability_probe():
    fast_busy = StubGenerator(response={"tier": "fast"})
    small_cap = StubGenerator(response={"tier": "small"})
    full = StubGenerator(response={"tier": "full"})

    chain = FallbackChain(
        [
            ChainTier("fast", fast_busy, is_available=lambda: False),
            ChainTier("small", small_cap, max_output=512, max_input_chars=100),
            ChainTier("full", full),
        ]
    )

    out = chain.generate_json("sys", "user", {}, max_output=1024)
    assert out == {"tier": "full"}
    assert fast_busy.calls == 0
    assert small_cap.calls == 0
    assert full.calls == 1


def test_fallback_chain_non_unavailable_error_does_not_cooldown():
    flaky = StubGenerator(error=ModelError("malformed JSON"))
    backup = StubGenerator(response={"ok": True})
    chain = FallbackChain([ChainTier("flaky", flaky), ChainTier("backup", backup)], cooldown_s=60.0)

    chain.generate_json("sys", "user", {})
    chain.generate_json("sys", "user", {})
    assert flaky.calls == 2


def test_fallback_chain_raises_when_all_fail():
    chain = FallbackChain([ChainTier("only", StubGenerator(error=ModelError("bad output")))])
    with pytest.raises(ModelError, match="Chain failed"):
        chain.generate_json("sys", "user", {})

    with pytest.raises(ModelError, match="at least one tier"):
        FallbackChain([])


def test_classify_media_error():
    assert classify_media_error("Sign in to confirm you're not a bot") == "session_required"
    assert classify_media_error("HTTP 403 private video") == "session_required"
    assert classify_media_error("Connection timed out") == "download_failed"
