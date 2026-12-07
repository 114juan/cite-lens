"""Multi-tier transcript parsing and exact timestamp alignment for verified quotes.

Handles heterogeneous ASR output formats such as fine-grained Whisper segments
(``[17.1-19.4 s] text``) and coarser Parakeet chunks (``[0-20 s] text``).

Key guarantees:
- Blank lines separate independent transcription tiers so quotes never match across
  two different ASR passes of the same audio.
- Multi-line continuation lines (common in chunked ASR outputs) are folded cleanly
  into the preceding timestamped segment.
- Quotes spanning multiple consecutive segments resolve to ``start_of_first - end_of_last``.
- When multiple tiers match, the narrowest duration span wins; on ties, the earlier
  (higher-resolution) tier wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from cite_lens.quotes import normalize_soft, split_fragments

# Matches lines like "[17.1-19.4 s] text" (Whisper) or "[0-20 s] text" (Parakeet).
_TIMESTAMP_LINE = re.compile(r"\[(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\s*s\]\s*(.*)")

Segment = tuple[str, str, str]  # (start_label, end_label, text)


@dataclass(frozen=True)
class TimestampMatch:
    """Resolved timestamp span for a quote inside a transcript tier."""

    start: float
    end: float
    start_label: str
    end_label: str
    group_index: int
    segment_start_index: int
    segment_end_index: int

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def formatted(self) -> str:
        return f"{self.start_label}-{self.end_label} s"


def parse_transcript_segments(text: str) -> list[list[Segment]]:
    """Parse ``[start-end s] ...`` lines into contiguous segment groups.

    Unmarked non-empty lines immediately following a timestamped line are appended to
    that segment (continuation lines). Blank lines close the active group so separate
    transcript tiers stay isolated.
    """
    groups: list[list[Segment]] = []
    current: list[Segment] = []
    for raw_line in (text or "").splitlines():
        stripped = raw_line.strip()
        match = _TIMESTAMP_LINE.match(stripped)
        if match:
            current.append((match.group(1), match.group(2), match.group(3)))
        elif current and stripped:
            start_lbl, end_lbl, prev_text = current[-1]
            joined = f"{prev_text} {stripped}".strip()
            current[-1] = (start_lbl, end_lbl, joined)
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def segments_from_records(
    *,
    fine_segments: Sequence[Mapping[str, Any]] | None = None,
    coarse_segments: Sequence[Mapping[str, Any]] | None = None,
    start_key: str = "start",
    end_key: str = "end",
    text_key: str = "text",
) -> list[list[Segment]]:
    """Build ordered segment tiers from structured ASR dictionaries.

    Fine-grained segments (e.g., Whisper word/sentence windows) are formatted to one
    decimal place and placed first; coarse chunks (e.g., 20 s Parakeet windows) are
    formatted as whole seconds and placed second.
    """
    tiers: list[list[Segment]] = []
    if fine_segments:
        fine = [
            (f"{float(item[start_key]):.1f}", f"{float(item[end_key]):.1f}", str(item.get(text_key) or ""))
            for item in fine_segments
            if item.get(text_key)
        ]
        if fine:
            tiers.append(fine)
    if coarse_segments:
        coarse = [
            (f"{float(item[start_key]):.0f}", f"{float(item[end_key]):.0f}", str(item.get(text_key) or ""))
            for item in coarse_segments
            if item.get(text_key)
        ]
        if coarse:
            tiers.append(coarse)
    return tiers


def join_segment_groups(groups: Sequence[Sequence[Segment]]) -> list[str]:
    """Return raw concatenated text for each segment group (without timestamp markers)."""
    return [" ".join(text for _, _, text in group) for group in groups]


def align_quote(quote: str, groups: Sequence[Sequence[Segment]]) -> TimestampMatch | None:
    """Locate ``quote`` across transcript tiers and return the narrowest ``TimestampMatch``.

    Fragments separated by ellipses must appear in order within the same group.
    If the quote crosses segment boundaries, the returned span covers from the start
    timestamp of the first matched segment to the end timestamp of the last matched
    segment. On equal duration ties, the earlier group wins.
    """
    fragments = split_fragments(quote)
    if not fragments:
        return None

    best: TimestampMatch | None = None
    for group_idx, raw_group in enumerate(groups):
        group = [seg for seg in raw_group if normalize_soft(seg[2])]
        if not group:
            continue
        texts = [normalize_soft(seg[2]) for seg in group]
        bounds: list[tuple[int, int]] = []
        cursor = 0
        for item in texts:
            bounds.append((cursor, cursor + len(item)))
            cursor += len(item) + 1
        joined = " ".join(texts)

        search_from = 0
        first_pos: int | None = None
        last_pos: int | None = None
        for fragment in fragments:
            idx = joined.find(fragment, search_from)
            if idx < 0:
                break
            if first_pos is None:
                first_pos = idx
            last_pos = search_from = idx + len(fragment)
        else:
            assert first_pos is not None and last_pos is not None
            seg_start = next(k for k, (_, end_pos) in enumerate(bounds) if first_pos < end_pos)
            seg_end = next(k for k, (_, end_pos) in enumerate(bounds) if last_pos - 1 < end_pos)
            start_lbl, end_lbl = group[seg_start][0], group[seg_end][1]
            candidate = TimestampMatch(
                start=float(start_lbl),
                end=float(end_lbl),
                start_label=start_lbl,
                end_label=end_lbl,
                group_index=group_idx,
                segment_start_index=seg_start,
                segment_end_index=seg_end,
            )
            if best is None or candidate.duration < best.duration:
                best = candidate
    return best


def align_quote_span(quote: str, groups: Sequence[Sequence[Segment]]) -> str | None:
    """Convenience wrapper returning ``"start-end s"`` or ``None`` if unmatched."""
    match = align_quote(quote, groups)
    return match.formatted if match else None
