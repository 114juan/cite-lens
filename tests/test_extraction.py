"""Unit tests for strict zero-hallucination schema helpers and extraction auditing."""

from cite_lens.extraction import (
    DEFAULT_SOCIAL_SCHEMA,
    audit_extraction,
    build_strict_schema,
    build_zero_hallucination_prompt,
    has_incomplete_collaborators,
    is_ui_overflow,
    normalize_handle,
    parse_metric_number,
    reconcile_collaborators,
    truncate_clean,
    validate_against_schema,
)


def test_parse_metric_number_variants():
    assert parse_metric_number("2.2K") == 2200
    assert parse_metric_number("125.6K Views") == 125600
    assert parse_metric_number("2,2 mil") == 2200
    assert parse_metric_number("3.054") == 3054
    assert parse_metric_number("1.5M") == 1_500_000
    assert parse_metric_number("2.1B") == 2_100_000_000
    assert parse_metric_number("no numbers here") is None
    assert parse_metric_number("") is None


def test_ui_overflow_and_handle_validation():
    assert is_ui_overflow("and 3 others")
    assert is_ui_overflow("y 2 más")
    assert is_ui_overflow("+4")
    assert not is_ui_overflow("alice_dev")

    assert normalize_handle("@alice.dev") == "alice.dev"
    assert normalize_handle("and 2 others") is None
    assert normalize_handle("123456") is None
    assert normalize_handle("bad handle with spaces") is None


def test_reconcile_collaborators_enforces_grounding():
    source = "Joint release by @main_author together with @verified_partner on stage."
    merged = reconcile_collaborators(
        model_handles=["@verified_partner", "@hallucinated_user", "y 2 más"],
        page_handles=["@page_dom_partner", "@main_author"],
        author_handle="main_author",
        source_text=source,
    )
    assert merged == ["page_dom_partner", "verified_partner"]


def test_has_incomplete_collaborators():
    assert has_incomplete_collaborators(
        {"author_handle": "alice", "collaborators": ["and 2 others"]},
        source_text="alice and 2 others",
        page_handles=["alice"],
    )
    assert not has_incomplete_collaborators(
        {"author_handle": "alice", "collaborators": ["bob"]},
        source_text="alice and 2 others",
        page_handles=["alice", "bob"],
    )


def test_build_strict_schema_and_validation():
    schema = build_strict_schema(
        {
            "summary_quote": {"type": "string"},
            "claims": {"type": "array", "items": {"type": "string"}},
            "verified": {"type": "boolean"},
        }
    )
    assert validate_against_schema(
        {"summary_quote": "abc", "claims": ["one"], "verified": True}, schema
    ) == []
    errors = validate_against_schema(
        {"summary_quote": "abc", "claims": ["one"], "verified": "yes", "extra": 1}, schema
    )
    assert any("unexpected property" in e for e in errors)
    assert any("expected boolean" in e for e in errors)


def test_audit_extraction_verifies_quotes_and_parses_metrics():
    source = (
        "Release notes: latency dropped by 64% after switching to quantized ONNX models. "
        "Likes: 4.5K, Views: 120K."
    )
    payload = {
        "author": "Engineering Team",
        "author_handle": "eng_team",
        "date_text": "2026-10-01",
        "body_text": "latency dropped by 64% after switching to quantized ONNX models",
        "metrics": {
            "likes": "4.5K",
            "comments": "88",
            "views": "120K",
            "shares": "",
            "reposts": "",
            "bookmarks": "",
        },
        "comments": [],
        "is_video": False,
        "mentioned_accounts": [],
        "collaborators": [],
    }
    report = audit_extraction(
        payload,
        source,
        schema=DEFAULT_SOCIAL_SCHEMA,
        quote_fields=["body_text"],
    )
    assert report.passed
    assert report.parsed_metrics == {"likes": 4500, "comments": 88, "views": 120_000}

    bad_payload = dict(payload, body_text="completely fabricated benchmark claim")
    bad_report = audit_extraction(
        bad_payload,
        source,
        schema=DEFAULT_SOCIAL_SCHEMA,
        quote_fields=["body_text"],
    )
    assert not bad_report.passed
    assert bad_report.unverified_quotes == ["completely fabricated benchmark claim"]


def test_prompt_and_truncate():
    prompt = build_zero_hallucination_prompt(
        "Extract citation metadata.",
        {"quote": "Exact excerpt from the transcript."},
    )
    assert "Copy verbatim" in prompt
    assert "- quote: Exact excerpt from the transcript." in prompt
    assert truncate_clean("  hello   world  ", 8) == "hello w…"
