<p align="center">
  <img src="https://img.shields.io/badge/cite--lens-v0.1.0-0045AD?style=flat-square" alt="cite-lens v0.1.0" />
  <img src="https://img.shields.io/badge/python-3.10%2B-009B48?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/deps-zero%20runtime-FFD500?style=flat-square" alt="Zero runtime dependencies" />
  <img src="https://img.shields.io/badge/hallucinations-0%25%20tolerated-B90000?style=flat-square" alt="Zero hallucinations" />
  <img src="https://img.shields.io/badge/license-MIT-FF5900?style=flat-square" alt="MIT License" />
</p>

# cite-lens

**Verifiable quote auditing, multi-tier transcript timestamp alignment, and zero-hallucination structured extraction for LLM, RAG, and video/audio pipelines.**

LLMs are great at synthesizing and classifying content, yet notoriously unreliable at copying verbatim quotes, pinpointing exact video timestamps, and avoiding fabricated fields. `cite-lens` moves verification out of the prompt and into deterministic, zero-dependency Python.

---

## Architecture

```mermaid
flowchart LR
    A["Raw Source Text<br/>&amp; ASR Transcript Tiers"] --> B["cite_lens.quotes<br/>NFKD + Smart-Quote<br/>+ Ellipsis Audit"]
    A --> C["cite_lens.timestamps<br/>Multi-Tier Segment Graph<br/>(Whisper Fine / Parakeet Coarse)"]
    D["LLM JSON Output<br/>via FallbackChain"] --> E["cite_lens.extraction<br/>Closed Schema + Metric Parser<br/>+ Grounded Entity Audit"]
    B --> E
    C --> F["Verified Citation<br/>+ Exact [start-end s] Span"]
    E --> F
```

## Core Capabilities

| Module | What it solves |
| --- | --- |
| `cite_lens.quotes` | Verifies literal quotes against primary text after NFKD accent folding, smart-quote unification, whitespace normalization, and ordered ellipsis fragment matching (`...`, `…`, `[…]`) with minimum-fragment guards. |
| `cite_lens.timestamps` | Parses `[start-end s]` transcript lines (including multi-line continuations and blank-line tier boundaries), aligns quotes spanning multiple consecutive segments, and selects the tightest timestamp span across fine (Whisper) and coarse (Parakeet) ASR tiers. |
| `cite_lens.extraction` | Builds closed JSON Schemas (`additionalProperties: False`), generates copy-only zero-hallucination system prompts, normalizes human-readable counters (`"2.2K"` -> `2200`, `"2,2 mil"` -> `2200`), filters UI overflow chrome (`"and 3 others"`, `"y 2 más"`), and audits extracted outputs deterministically. |
| `cite_lens.chain` | Thread-safe, provider-agnostic `FallbackChain` with per-tier input/output budgets, live availability probes, and automatic cooldown circuit breaking for transient model outages. |

---

## Installation

```bash
pip install -e ".[dev]"
```

Zero third-party runtime dependencies — pure Python 3.10+ standard library.

---

## Quickstart

### 1. Literal Quote Verification

```python
from cite_lens import verify_quote, audit_quotes

source = "La evaluación determinista reduce alucinaciones en pipelines RAG de producción."

assert verify_quote("«La evaluacion determinista ... pipelines RAG»", source) is True
assert verify_quote("frase inventada por el modelo", source) is False

report = audit_quotes(["evaluacion determinista reduce alucinaciones", "short"], source)
for item in report:
    print(item.verified, item.reason)
```

### 2. Multi-Tier Transcript Timestamp Alignment

```python
from cite_lens import parse_transcript_segments, align_quote

transcript = """
[12.0-14.5 s] We benchmarked ONNX Parakeet on CPU
[14.5-17.2 s] and added Silero VAD gating to eliminate
[17.2-19.8 s] hallucinations on silent audio streams.

[0-20 s] We benchmarked ONNX Parakeet on CPU and added Silero VAD gating to eliminate hallucinations on silent audio streams.
"""

groups = parse_transcript_segments(transcript)
match = align_quote("added Silero VAD gating ... silent audio streams", groups)

print(match.formatted)  # "14.5-19.8 s" (automatically picks finer tier over 0-20 s)
```

### 3. Zero-Hallucination Extraction Audit & Metric Parsing

```python
from cite_lens import (
    DEFAULT_SOCIAL_SCHEMA,
    audit_extraction,
    parse_metric_number,
    reconcile_collaborators,
)

assert parse_metric_number("125.6K Views") == 125_600

collaborators = reconcile_collaborators(
    model_handles=["@verified_partner", "@hallucinated_handle", "and 2 others"],
    page_handles=["@dom_partner"],
    author_handle="main_author",
    source_text="Built jointly with @verified_partner.",
)
# -> ["dom_partner", "verified_partner"]

audit = audit_extraction(
    payload=extracted_json,
    source_text=raw_page_text,
    schema=DEFAULT_SOCIAL_SCHEMA,
    quote_fields=["body_text"],
)
assert audit.passed
```

### 4. Resilient Model Fallback Chain

```python
from cite_lens import ChainTier, FallbackChain

chain = FallbackChain(
    tiers=[
        ChainTier("local-primary", local_client, is_available=local_client.has_free_slot),
        ChainTier("local-small", small_client, max_output=512, max_input_chars=8_000),
        ChainTier("remote-fallback", remote_client),
    ],
    cooldown_s=60.0,
)

result = chain.generate_json(system_prompt, user_prompt, schema, max_output=2048)
print(chain.last_model_used, chain.usage_report())
```

---

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
