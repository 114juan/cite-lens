"""Zero-hallucination structured extraction helpers, metric normalization, and schema auditing.

Design principles:
- LLMs copy raw text and numbers verbatim (``"2.2K"``, ``"125.6K"``) and leave absent
  fields empty; deterministic code parses numbers and reconciles structured fields.
- Closed JSON schemas (`additionalProperties: False`) prevent schema drift.
- UI overflow chrome (``"and 3 others"``, ``"y 2 mas"``, ``"+2"``) is detected and
  filtered out rather than polluted into collaborator arrays.
- Extracted entities or quotes can be audited deterministically against ground-truth
  page/document text before downstream storage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from cite_lens.quotes import verify_quote

_METRIC_MULTIPLIERS = {
    "k": 1_000,
    "mil": 1_000,
    "m": 1_000_000,
    "mm": 1_000_000,
    "millones": 1_000_000,
    "b": 1_000_000_000,
}

_HANDLE_RE = re.compile(r"[A-Za-z0-9_.]{1,50}")
_UI_OVERFLOW_RE = re.compile(
    r"(?:(?:and|y|e|et)\s+)?\+?\d+\s+(?:others?|more|m[a\u00e1]s|otr[oa]s?|autres?)|\+\d+",
    re.IGNORECASE,
)
_UI_OVERFLOW_IN_TEXT_RE = re.compile(
    r"(?<!\w)(?:and|y)\s+\d+\s+(?:others?|more|m[a\u00e1]s)(?!\w)",
    re.IGNORECASE,
)


DEFAULT_SOCIAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "author",
        "author_handle",
        "date_text",
        "body_text",
        "metrics",
        "comments",
        "is_video",
        "mentioned_accounts",
        "collaborators",
    ],
    "properties": {
        "author": {"type": "string"},
        "author_handle": {"type": "string"},
        "date_text": {"type": "string"},
        "body_text": {"type": "string"},
        "metrics": {
            "type": "object",
            "additionalProperties": False,
            "required": ["likes", "comments", "views", "shares", "reposts", "bookmarks"],
            "properties": {
                key: {"type": "string"}
                for key in ("likes", "comments", "views", "shares", "reposts", "bookmarks")
            },
        },
        "comments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["author", "text"],
                "properties": {"author": {"type": "string"}, "text": {"type": "string"}},
            },
        },
        "is_video": {"type": "boolean"},
        "mentioned_accounts": {"type": "array", "items": {"type": "string"}},
        "collaborators": {"type": "array", "items": {"type": "string"}},
    },
}


def truncate_clean(text: Any, limit: int) -> str:
    """Collapse internal whitespace and truncate cleanly with an ellipsis."""
    collapsed = " ".join(str(text or "").split())
    if limit <= 0:
        return ""
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "\u2026"


def parse_metric_number(raw: str | None) -> int | None:
    """Parse abbreviated human-readable counters into integers.

    Examples:
        - ``"2.2K"`` -> ``2200``
        - ``"125.6K Views"`` -> ``125600``
        - ``"2,2 mil"`` -> ``2200``
        - ``"3.054"`` -> ``3054``
        - ``"1.5M"`` -> ``1500000``
    """
    if not raw:
        return None
    match = re.search(r"(\d+(?:[.,]\d+)*)\s*(k|mil|mm|m|millones|b)?\b", raw.strip().lower())
    if not match:
        return None
    number_str, suffix = match.group(1), match.group(2)
    if suffix:
        value = float(number_str.replace(",", "."))
        return int(round(value * _METRIC_MULTIPLIERS[suffix]))
    return int(number_str.replace(".", "").replace(",", ""))


def is_ui_overflow(candidate: Any) -> bool:
    """Detect interface overflow labels like ``"and 3 others"``, ``"y 2 mas"``, or ``"+2"``."""
    text = " ".join(str(candidate or "").split())
    return bool(text) and bool(
        _UI_OVERFLOW_RE.fullmatch(text) or re.search(r"\s(?:others?|more|m[a\u00e1]s)$", text, re.IGNORECASE)
    )


def normalize_handle(candidate: Any) -> str | None:
    """Normalize a social handle (without ``@``) or return ``None`` if invalid."""
    text = str(candidate or "").strip().lstrip("@")
    if not text or is_ui_overflow(text) or not _HANDLE_RE.fullmatch(text) or text.isdigit():
        return None
    return text


def _appears_in_text(handle: str, source_text: str) -> bool:
    pattern = r"(?<![\w.])@?" + re.escape(handle) + r"(?!\w)"
    return bool(re.search(pattern, source_text or "", re.IGNORECASE))


def reconcile_collaborators(
    model_handles: Iterable[Any] | None,
    page_handles: Iterable[Any] | None = None,
    *,
    author_handle: str | None = None,
    source_text: str | None = None,
    limit: int = 30,
) -> list[str]:
    """Merge page-extracted handles with model-extracted handles under strict grounding.

    Handles extracted directly from page metadata/DOM links take precedence.
    Model-emitted handles are accepted only if they are syntactically valid, not UI
    overflow strings, and literally written inside ``source_text`` (when provided).
    """
    output: list[str] = []
    seen = {str(author_handle or "").strip().lstrip("@").lower()} - {""}
    candidates = [(item, True) for item in (page_handles or ())] + [
        (item, False) for item in (model_handles or ())
    ]
    for raw, from_page in candidates:
        handle = normalize_handle(raw)
        if not handle or handle.lower() in seen:
            continue
        if not from_page and source_text is not None and not _appears_in_text(handle, source_text):
            continue
        seen.add(handle.lower())
        output.append(handle)
        if len(output) >= limit:
            break
    return output


def has_incomplete_collaborators(
    extracted: Mapping[str, Any],
    *,
    source_text: str = "",
    page_handles: Iterable[Any] | None = None,
    author_handle: str | None = None,
) -> bool:
    """Return True when UI overflow indicates hidden collaborators not captured by metadata."""
    if "collaborators_incomplete" in extracted:
        return bool(extracted["collaborators_incomplete"])
    author = str(author_handle or extracted.get("author_handle") or "").strip().lstrip("@").lower()
    other_page = [
        h for h in (page_handles or ()) if str(h or "").strip().lstrip("@").lower() not in ("", author)
    ]
    if other_page:
        return False
    raw_collabs = extracted.get("collaborators") or []
    return any(is_ui_overflow(c) for c in raw_collabs) or bool(_UI_OVERFLOW_IN_TEXT_RE.search(source_text or ""))


def build_strict_schema(
    properties: Mapping[str, Mapping[str, Any]],
    *,
    required: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Build a closed JSON Schema object (`additionalProperties: False`) for structured outputs."""
    props = {k: dict(v) for k, v in properties.items()}
    req = list(required) if required is not None else list(props.keys())
    return {
        "type": "object",
        "additionalProperties": False,
        "required": req,
        "properties": props,
    }


def build_zero_hallucination_prompt(
    task_description: str,
    field_rules: Mapping[str, str],
) -> str:
    """Build a deterministic copy-only system prompt for strict schema extraction."""
    lines = [
        task_description.strip(),
        "Copy verbatim from the provided source text; never summarize, infer, or fabricate.",
        'If a field does not appear explicitly in the source text, return "" (or an empty list).',
        "Copy numerical counters exactly as written (e.g., '2.2K', '125.6K'); do not convert them.",
        "Ignore navigation chrome, login banners, cookie notices, and unrelated recommendations.",
    ]
    for field_name, rule in field_rules.items():
        lines.append(f"- {field_name}: {rule}")
    return "\n".join(lines)


def validate_against_schema(payload: Any, schema: Mapping[str, Any], path: str = "$") -> list[str]:
    """Lightweight recursive JSON Schema validator (stdlib-only) for strict extraction outputs."""
    errors: list[str] = []
    expected_type = schema.get("type")

    if expected_type == "object":
        if not isinstance(payload, dict):
            return [f"{path}: expected object, got {type(payload).__name__}"]
        props = schema.get("properties") or {}
        for req_key in schema.get("required") or ():
            if req_key not in payload:
                errors.append(f"{path}.{req_key}: missing required field")
        if schema.get("additionalProperties") is False:
            for key in payload:
                if key not in props:
                    errors.append(f"{path}.{key}: unexpected property")
        for key, sub_schema in props.items():
            if key in payload:
                errors.extend(validate_against_schema(payload[key], sub_schema, f"{path}.{key}"))
    elif expected_type == "array":
        if not isinstance(payload, list):
            return [f"{path}: expected array, got {type(payload).__name__}"]
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, item in enumerate(payload):
                errors.extend(validate_against_schema(item, item_schema, f"{path}[{idx}]"))
    elif expected_type == "string":
        if not isinstance(payload, str):
            errors.append(f"{path}: expected string, got {type(payload).__name__}")
    elif expected_type == "boolean":
        if not isinstance(payload, bool):
            errors.append(f"{path}: expected boolean, got {type(payload).__name__}")
    elif expected_type == "integer":
        if not isinstance(payload, int) or isinstance(payload, bool):
            errors.append(f"{path}: expected integer, got {type(payload).__name__}")
    elif expected_type == "number":
        if not isinstance(payload, (int, float)) or isinstance(payload, bool):
            errors.append(f"{path}: expected number, got {type(payload).__name__}")
    return errors


@dataclass
class ExtractionAudit:
    """Result of schema validation and quote-grounding verification for an LLM output."""

    valid_schema: bool
    schema_errors: list[str] = field(default_factory=list)
    verified_quotes: list[str] = field(default_factory=list)
    unverified_quotes: list[str] = field(default_factory=list)
    parsed_metrics: dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.valid_schema and not self.unverified_quotes


def audit_extraction(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    schema: Mapping[str, Any] | None = None,
    quote_fields: Iterable[str] = (),
    metrics_field: str | None = "metrics",
    min_fragment_chars: int = 8,
) -> ExtractionAudit:
    """Validate an extracted JSON object against schema rules and source-text grounding."""
    schema_errors = validate_against_schema(payload, schema) if schema is not None else []
    verified: list[str] = []
    unverified: list[str] = []

    for field_name in quote_fields:
        value = payload.get(field_name)
        items = value if isinstance(value, list) else ([value] if isinstance(value, str) and value.strip() else [])
        for candidate in items:
            if not isinstance(candidate, str) or not candidate.strip():
                continue
            if verify_quote(candidate, source_text, min_fragment_chars=min_fragment_chars):
                verified.append(candidate)
            else:
                unverified.append(candidate)

    parsed_metrics: dict[str, int] = {}
    if metrics_field and isinstance(payload.get(metrics_field), Mapping):
        for key, raw_val in payload[metrics_field].items():
            if isinstance(raw_val, str):
                num = parse_metric_number(raw_val)
                if num is not None:
                    parsed_metrics[key] = num

    return ExtractionAudit(
        valid_schema=not schema_errors,
        schema_errors=schema_errors,
        verified_quotes=verified,
        unverified_quotes=unverified,
        parsed_metrics=parsed_metrics,
    )
