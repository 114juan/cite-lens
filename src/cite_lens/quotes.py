"""Literal quote normalization and verification against source text.

Designed for RAG and LLM evaluation pipelines where every cited excerpt must be
verifiably grounded in the original document or transcript, while tolerating
harmless typographic differences (accents, letter case, curly quotes, extra
whitespace, and ellipsis trims such as ``...`` or ``[...]``).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

_SMART_QUOTES = str.maketrans(
    {
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u00a0": " ",
    }
)
_ELLIPSIS_SPLIT = re.compile(r"\s*(?:\[\s*(?:\u2026|\.\.\.)\s*\]|\.\.\.|\u2026)\s*")
_EDGE_PUNCTUATION = " .,;:!\u00a1?\u00bf\"'"


def fold_accents(text: str) -> str:
    """Lowercase text and strip Unicode combining diacritical marks (NFKD)."""
    normalized = unicodedata.normalize("NFKD", str(text or "").lower())
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_soft(text: str) -> str:
    """Fold accents, unify smart quotes, and collapse whitespace without trimming edge punctuation.

    Preserving boundary punctuation ensures adjacent transcript segments can be joined
    without losing punctuation characters needed for cross-segment matching.
    """
    return " ".join(fold_accents(str(text or "").translate(_SMART_QUOTES)).split())


def normalize_quote(text: str) -> str:
    """Canonical form for quote-to-source verification."""
    return normalize_soft(text).strip(_EDGE_PUNCTUATION)


def split_fragments(quote: str) -> list[str]:
    """Split an ellipsized quote (``...``, ``…``, ``[…]``) into normalized fragments."""
    return [part for raw in _ELLIPSIS_SPLIT.split(quote or "") if (part := normalize_quote(raw))]


def verify_quote(
    quote: str,
    source: str,
    *,
    min_fragment_chars: int = 8,
    require_order: bool = True,
) -> bool:
    """Return True if every fragment of ``quote`` appears verbatim in ``source``.

    Args:
        quote: Candidate quote emitted by an LLM or extractor.
        source: Ground-truth source text (document, post body, or joined transcript).
        min_fragment_chars: Minimum normalized character count per fragment to reject
            trivially short matches (e.g., ``"yes"`` or ``"the"``).
        require_order: When True, multi-fragment ellipsized quotes must appear in
            monotonic left-to-right order within ``source``.
    """
    fragments = split_fragments(quote)
    if not fragments:
        return False
    canonical_source = normalize_quote(source)
    if not canonical_source:
        return False

    cursor = 0
    for fragment in fragments:
        if len(fragment) < min_fragment_chars:
            return False
        if require_order:
            idx = canonical_source.find(fragment, cursor)
            if idx < 0:
                return False
            cursor = idx + len(fragment)
        else:
            if fragment not in canonical_source:
                return False
    return True


@dataclass(frozen=True)
class QuoteAuditResult:
    """Audit outcome for a single candidate quote."""

    quote: str
    verified: bool
    fragments: tuple[str, ...]
    reason: str | None = None


def audit_quotes(
    quotes: Iterable[str],
    source: str,
    *,
    min_fragment_chars: int = 8,
    require_order: bool = True,
) -> list[QuoteAuditResult]:
    """Audit a batch of candidate quotes against a single ground-truth source."""
    canonical_source = normalize_quote(source)
    results: list[QuoteAuditResult] = []
    for quote in quotes:
        fragments = split_fragments(quote)
        if not fragments:
            results.append(QuoteAuditResult(quote=quote, verified=False, fragments=(), reason="empty_quote"))
            continue
        too_short = next((f for f in fragments if len(f) < min_fragment_chars), None)
        if too_short is not None:
            results.append(
                QuoteAuditResult(
                    quote=quote,
                    verified=False,
                    fragments=tuple(fragments),
                    reason="fragment_too_short",
                )
            )
            continue
        if verify_quote(
            quote,
            canonical_source,
            min_fragment_chars=min_fragment_chars,
            require_order=require_order,
        ):
            results.append(QuoteAuditResult(quote=quote, verified=True, fragments=tuple(fragments)))
        else:
            results.append(
                QuoteAuditResult(
                    quote=quote,
                    verified=False,
                    fragments=tuple(fragments),
                    reason="not_found_in_source",
                )
            )
    return results
