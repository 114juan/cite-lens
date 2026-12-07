"""Unit tests for literal quote normalization and verification."""

from cite_lens.quotes import (
    audit_quotes,
    fold_accents,
    normalize_quote,
    normalize_soft,
    split_fragments,
    verify_quote,
)


def test_fold_accents_and_smart_quotes():
    assert fold_accents("Información Crítica") == "informacion critica"
    assert normalize_soft("  «Hola»,  dijo   ‘él’! ") == '"hola", dijo \'el\'!'
    assert normalize_quote("  «Hola, mundo!»  ") == "hola, mundo"


def test_verify_quote_exact_and_typographic_variants():
    source = "La evaluación determinista reduce alucinaciones en pipelines RAG de producción."
    assert verify_quote("La evaluacion determinista reduce alucinaciones", source)
    assert verify_quote("«LA EVALUACIÓN DETERMINISTA»", source)
    assert not verify_quote("La evaluacion probabilistica inventa citas", source)


def test_verify_quote_with_ellipsis_and_ordering():
    source = (
        "First we normalize diacritics and smart quotes, then we map each fragment "
        "to exact transcript boundaries without inventing any intermediate words."
    )
    assert verify_quote("normalize diacritics ... exact transcript boundaries", source)
    assert verify_quote("normalize diacritics […] without inventing any", source)
    # Out-of-order fragments fail when require_order=True
    assert not verify_quote("exact transcript boundaries ... normalize diacritics", source)
    assert verify_quote(
        "exact transcript boundaries ... normalize diacritics",
        source,
        require_order=False,
    )


def test_verify_quote_rejects_too_short_fragments():
    source = "Yes, the latency dropped from 420 ms to 85 ms in production."
    assert not verify_quote("Yes", source)
    assert not verify_quote("Yes ... dropped from 420 ms", source)
    assert verify_quote("latency dropped from 420 ms to 85 ms", source)


def test_split_fragments_handles_mixed_delimiters():
    parts = split_fragments("first phrase… second phrase [...] third phrase...")
    assert parts == ["first phrase", "second phrase", "third phrase"]


def test_audit_quotes_batch_reasons():
    source = "Zero-hallucination pipelines verify every quote against primary sources."
    results = audit_quotes(
        [
            "verify every quote against primary sources",
            "short",
            "",
            "fabricated statement never spoken",
        ],
        source,
    )
    assert [r.verified for r in results] == [True, False, False, False]
    assert [r.reason for r in results] == [None, "fragment_too_short", "empty_quote", "not_found_in_source"]
