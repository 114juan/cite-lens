"""Unit tests for multi-tier transcript parsing and quote timestamp alignment."""

from cite_lens.timestamps import (
    align_quote,
    align_quote_span,
    join_segment_groups,
    parse_transcript_segments,
    segments_from_records,
)

SAMPLE_TRANSCRIPT = """
[12.0-14.5 s] We benchmarked ONNX Parakeet on CPU
[14.5-17.2 s] and added Silero VAD gating to eliminate
[17.2-19.8 s] hallucinations on silent audio streams.

[0-20 s] Intro music playing. We benchmarked ONNX Parakeet on CPU and added
Silero VAD gating to eliminate hallucinations on silent audio streams.
[20-40 s] In the second section we verify every extracted quote deterministically.
"""


def test_parse_transcript_segments_groups_and_continuations():
    groups = parse_transcript_segments(SAMPLE_TRANSCRIPT)
    assert len(groups) == 2
    assert len(groups[0]) == 3
    assert len(groups[1]) == 2
    assert "Silero VAD gating" in groups[1][0][2]


def test_align_quote_prefers_finer_tier_span():
    groups = parse_transcript_segments(SAMPLE_TRANSCRIPT)
    match = align_quote("benchmarked ONNX Parakeet on CPU", groups)
    assert match is not None
    assert match.formatted == "12.0-14.5 s"
    assert match.group_index == 0
    assert round(match.duration, 2) == 2.5


def test_align_quote_spanning_multiple_segments():
    groups = parse_transcript_segments(SAMPLE_TRANSCRIPT)
    span = align_quote_span(
        "added Silero VAD gating to eliminate hallucinations on silent audio",
        groups,
    )
    assert span == "14.5-19.8 s"


def test_align_quote_with_ellipsis_across_segments():
    groups = parse_transcript_segments(SAMPLE_TRANSCRIPT)
    span = align_quote_span("benchmarked ONNX Parakeet ... silent audio streams", groups)
    assert span == "12.0-19.8 s"


def test_align_quote_falls_back_to_coarse_tier():
    groups = parse_transcript_segments(SAMPLE_TRANSCRIPT)
    span = align_quote_span("verify every extracted quote deterministically", groups)
    assert span == "20-40 s"


def test_align_quote_does_not_cross_separate_groups():
    text = """
    [0.0-5.0 s] End of tier one sentence
    
    [5.0-10.0 s] start of tier two sentence
    """
    groups = parse_transcript_segments(text)
    assert align_quote("tier one sentence start of tier two", groups) is None


def test_segments_from_records_and_tie_breaking():
    tiers = segments_from_records(
        fine_segments=[{"start": 10.0, "end": 15.0, "text": "Exact same duration phrase here"}],
        coarse_segments=[{"start": 10, "end": 15, "text": "Exact same duration phrase here"}],
    )
    match = align_quote("Exact same duration phrase here", tiers)
    assert match is not None
    assert match.group_index == 0
    assert match.formatted == "10.0-15.0 s"
    assert len(join_segment_groups(tiers)) == 2
