"""Resilient fallback chain for structured JSON generators and sanitized media error taxonomy.

Provides a provider-agnostic ``StructuredGenerator`` protocol and a thread-safe
``FallbackChain`` with per-tier payload ceilings, live availability probes, and
cooldown circuit breaking for transient provider outages.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

logger = logging.getLogger(__name__)


class ModelError(RuntimeError):
    """Non-retryable model output or configuration failure (e.g. truncated or malformed JSON)."""


class ModelUnavailableError(ModelError):
    """Transient availability failure (timeout, 429, 5xx) that triggers tier cooldown."""


class MediaError(RuntimeError):
    """Sanitized media retrieval/decoding error without leaking raw URLs or upstream stderr."""


_AUTH_REQUIRED_RE = re.compile(
    r"login|log in|sign in|private|confirm you|authenticat|age-restricted|rate-limit",
    re.IGNORECASE,
)


def classify_media_error(error: Exception | str) -> str:
    """Classify a raw media download exception into a safe, non-leaking reason code."""
    return "session_required" if _AUTH_REQUIRED_RE.search(str(error)) else "download_failed"


class StructuredGenerator(Protocol):
    """Minimal contract for any LLM client producing schema-constrained JSON objects."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, Any],
        *,
        max_output: int = 2048,
    ) -> dict[str, Any]: ...


@dataclass
class ChainTier:
    """One model tier inside a ``FallbackChain``.

    Attributes:
        name: Human-readable tier identifier recorded in audit telemetry.
        client: Any object implementing ``StructuredGenerator``.
        max_output: Optional upper bound on ``max_output`` this tier accepts.
        max_input_chars: Optional upper bound on ``len(system_prompt) + len(user_prompt)``.
        is_available: Optional zero-arg probe (e.g. checking local inference server slots).
    """

    name: str
    client: StructuredGenerator
    max_output: int | None = None
    max_input_chars: int | None = None
    is_available: Callable[[], bool] | None = None
    cooldown_until: float = 0.0
    stats: dict[str, int] = field(default_factory=lambda: {"calls": 0, "failures": 0, "skips": 0})

    def accepts(self, system_prompt: str, user_prompt: str, max_output: int) -> bool:
        if self.max_output is not None and max_output > self.max_output:
            return False
        if self.max_input_chars is not None and (len(system_prompt) + len(user_prompt)) > self.max_input_chars:
            return False
        return True


class FallbackChain:
    """Ordered fallback router across multiple ``StructuredGenerator`` tiers.

    - Tiers failing with ``ModelUnavailableError`` enter a cooldown window (`cooldown_s`)
      so subsequent requests bypass them immediately instead of paying repeated timeouts.
    - Tiers failing with ``ModelError`` (e.g., malformed JSON) fall through to the next
      tier without entering cooldown.
    - ``last_model_used`` tracks which tier fulfilled the latest call on the current thread.
    """

    def __init__(self, tiers: list[ChainTier], *, cooldown_s: float = 60.0) -> None:
        if not tiers:
            raise ModelError("FallbackChain requires at least one tier")
        self.tiers = tiers
        self.cooldown_s = float(cooldown_s)
        self._lock = threading.Lock()
        self._local = threading.local()

    @property
    def last_model_used(self) -> str | None:
        return getattr(self._local, "model_name", None)

    def usage_report(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {tier.name: dict(tier.stats) for tier in self.tiers}

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Mapping[str, Any],
        *,
        max_output: int = 2048,
    ) -> dict[str, Any]:
        errors: list[str] = []
        any_unavailable = False
        now = time.monotonic()

        for tier in self.tiers:
            in_cooldown = now < tier.cooldown_until
            if not tier.accepts(system_prompt, user_prompt, max_output) or in_cooldown:
                with self._lock:
                    tier.stats["skips"] += 1
                any_unavailable = any_unavailable or in_cooldown
                continue
            if tier.is_available is not None and not tier.is_available():
                with self._lock:
                    tier.stats["skips"] += 1
                continue

            try:
                result = tier.client.generate_json(
                    system_prompt, user_prompt, schema, max_output=max_output
                )
            except ModelUnavailableError as exc:
                logger.warning("Tier %s unavailable (%s); cooling down for %.0fs", tier.name, exc, self.cooldown_s)
                with self._lock:
                    tier.stats["failures"] += 1
                    tier.cooldown_until = time.monotonic() + self.cooldown_s
                errors.append(f"{tier.name}: {exc}")
                any_unavailable = True
                continue
            except ModelError as exc:
                logger.warning("Tier %s failed (%s); falling through", tier.name, exc)
                with self._lock:
                    tier.stats["failures"] += 1
                errors.append(f"{tier.name}: {exc}")
                continue

            with self._lock:
                tier.stats["calls"] += 1
            self._local.model_name = tier.name
            return result

        self._local.model_name = None
        detail = "; ".join(errors) or "no tier accepted the request or all tiers are cooling down"
        if any_unavailable or not errors:
            raise ModelUnavailableError(f"Chain unavailable: {detail}")
        raise ModelError(f"Chain failed: {detail}")
