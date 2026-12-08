# cite-lens

`v0.1.0` · `Python 3.10+` · `zero runtime dependencies` · `MIT`

Small Python library that checks whether LLM quotes actually exist in the source text, snaps matched quotes to `[start-end s]` transcript timestamps, and validates closed JSON outputs.

I extracted this from RAG and audio pipelines after seeing models slightly rewrite quotes, guess wrong timestamps, or slip extra fields into JSON. Instead of asking the prompt to be careful, `cite-lens` checks the outputs with plain Python.

## Flow

```mermaid
flowchart LR
    A["Source Text &amp;<br/>ASR Transcript Tiers"] --> B["cite_lens.quotes<br/>Accent + Quote<br/>+ Ellipsis Check"]
    A --> C["cite_lens.timestamps<br/>Multi-Tier Segments<br/>(Whisper / Parakeet)"]
    D["LLM JSON Output<br/>via FallbackChain"] --> E["cite_lens.extraction<br/>Closed Schema + Metrics<br/>+ Entity Audit"]
    B --> E
    C --> F["Verified Quote<br/>+ [start-end s] Span"]
    E --> F
```

## Modules

| Module | What it does |
| --- | --- |
| `cite_lens.quotes` | Checks literal quotes against source text after NFKD accent folding, smart-quote normalization, whitespace cleanup, and ordered ellipsis splitting (`...`, `…`, `[…]`) with a minimum fragment length check. |
| `cite_lens.timestamps` | Parses `[start-end s]` transcript lines (including multi-line wraps and blank-line tier splits), matches quotes across consecutive segments, and picks the tightest span across fine (Whisper) and coarse (Parakeet) tiers. |
| `cite_lens.extraction` | Builds closed JSON Schemas (`additionalProperties: False`), generates copy-only extraction prompts, parses abbreviated counts (`"2.2K"` -> `2200`, `"2,2 mil"` -> `2200`), filters UI overflow text (`"and 3 others"`, `"y 2 más"`), and audits outputs against source text. |
| `cite_lens.chain` | Thread-safe `FallbackChain` for any structured JSON client, with per-tier size caps, live slot probes, and cooldown pauses when a provider goes down. |

## Install

```bash
pip install -e ".[dev]"
```

Pure Python 3.10+ standard library. No third-party runtime packages required.

## Usage

### 1. Literal Quote Verification

```python
from cite_lens import verify_quote, audit_quotes

source = "La actualización bajó la latencia de 420 ms a 85 ms en el servidor local."

assert verify_quote("«La actualizacion bajo la latencia ... servidor local»", source) is True
assert verify_quote("frase inventada por el modelo", source) is False

report = audit_quotes(["bajo la latencia de 420 ms a 85 ms", "short"], source)
for item in report:
    print(item.verified, item.reason)
```

### 2. Multi-Tier Transcript Timestamp Alignment

```python
from cite_lens import parse_transcript_segments, align_quote

transcript = """
[12.0-14.5 s] We benchmarked ONNX Parakeet on CPU
[14.5-17.2 s] and added Silero VAD gating to stop
[17.2-19.8 s] false text on silent audio clips.

[0-20 s] We benchmarked ONNX Parakeet on CPU and added Silero VAD gating to stop false text on silent audio clips.
"""

groups = parse_transcript_segments(transcript)
match = align_quote("added Silero VAD gating ... silent audio clips", groups)

print(match.formatted)  # "14.5-19.8 s" (picks the finer tier over 0-20 s)
```

### 3. Extraction Audit and Metric Parsing

```python
from cite_lens import (
    DEFAULT_SOCIAL_SCHEMA,
    audit_extraction,
    parse_metric_number,
    reconcile_collaborators,
)

assert parse_metric_number("125.6K Views") == 125_600

collaborators = reconcile_collaborators(
    model_handles=["@verified_partner", "@made_up_handle", "and 2 others"],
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

### 4. Model Fallback Chain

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

## Limitations

- Quote checks verify literal (accent/quote-normalized) substrings. Paraphrases or reworded claims return `False` on purpose.
- Timestamp accuracy is bounded by the ASR segments you feed in; coarse 20 s chunks will only resolve to 20 s spans unless a finer tier is present.
- `validate_against_schema` covers common extraction JSON types (`object`, `array`, `string`, `boolean`, `integer`, `number`, `required`, `additionalProperties`), not the full JSON Schema Draft 2020-12 spec.

## Tests

```bash
pytest -v
```

## License

MIT. See [LICENSE](LICENSE).
