# converse-local

<p>
  <a href="https://github.com/gorbenborgen-maker/converse-local/actions/workflows/ci.yml"><img src="https://github.com/gorbenborgen-maker/converse-local/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/converse-local/"><img src="https://img.shields.io/pypi/v/converse-local" alt="PyPI version"></a>
  <a href="https://pypi.org/project/converse-local/"><img src="https://img.shields.io/pypi/pyversions/converse-local" alt="Python"></a>
  <a href="https://github.com/gorbenborgen-maker/converse-local/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Local AWS Bedrock `Converse`, `ConverseStream`, `ApplyGuardrail`, and `CountTokens` emulator with an Ollama/OpenAI bridge, prompt-cache prefix drift auditor, VCR cassette replayer, and mid-stream fault-injection harness.

Zero cloud credentials. Zero billing. Zero telemetry. Point `AWS_ENDPOINT_URL_BEDROCK_RUNTIME` at `converse-local` and run your existing `boto3`, AWS SDK, or Strands code unchanged.

## Why this exists

- `moto` does not implement `converse`, `converse_stream`, `apply_guardrail`, or `count_tokens` for `bedrock-runtime`.
- LocalStack gates Bedrock behind a paid Pro tier.
- `aws/aws-emulator` returns static placeholder text without running a local LLM.
- Real Bedrock `ConverseStream` emits **camelCase** mid-stream exceptions (`throttlingException`, `serviceUnavailableException`) instead of PascalCase, which breaks naive retry handlers until you hit production.

## Quickstart

```bash
pip install converse-local
```

### 1. Bridge Bedrock `Converse` to local Ollama (or llama.cpp / vLLM / CallBrace)

```bash
converse-local serve --upstream http://127.0.0.1:11434/v1 --model qwen3:8b --strict-aws
```

Then run standard `boto3` or `strands-agents` with zero code changes:

```bash
export AWS_ENDPOINT_URL_BEDROCK_RUNTIME=http://127.0.0.1:8788
export AWS_ACCESS_KEY_ID=test
export AWS_SECRET_ACCESS_KEY=test
export AWS_DEFAULT_REGION=us-east-1
python examples/boto3_quickstart.py
```

### 2. Reproduce mid-stream camelCase `throttlingException` in `pytest`

`converse-local` ships a `pytest11` plugin (`converse_local` fixture) that starts an isolated server on a free localhost port and sets the AWS environment variables automatically:

```python
import boto3
import pytest
from botocore.exceptions import EventStreamError

def test_retry_survives_midstream_camel_throttling(converse_local):
    converse_local.set_mock_response("Recovered stream output after retry.")
    # Inject real AWS camelCase throttlingException after 2 chunks on attempt 1 only
    converse_local.inject_error("throttlingException", after_chunks=2, casing="camel", hits=1)

    client = boto3.client("bedrock-runtime")
    resp = client.converse_stream(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": "hello"}]}],
    )
    with pytest.raises(EventStreamError):
        list(resp["stream"])

    # Second attempt succeeds cleanly
    resp2 = client.converse_stream(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": "hello"}]}],
    )
    chunks = [
        ev["contentBlockDelta"]["delta"]["text"]
        for ev in resp2["stream"]
        if "contentBlockDelta" in ev
    ]
    assert "".join(chunks) == "Recovered stream output after retry."
```

### 3. Local Guardrails, `CountTokens`, and Prompt-Cache Drift Audit

- **`ApplyGuardrail` & inline `guardrailConfig`:** Configure blocked terms, regexes, or PII checks via CLI (`--guardrail-block-term`, `--guardrail-block-pii`), TOML, or `converse_local.set_guardrail_policy(...)` to deterministically test `GUARDRAIL_INTERVENED` and selective `guardContent` blocks offline.
- **`CountTokens`:** Supports `POST /model/{modelId}/count-tokens` for local prompt-budgeting tests.
- **Multi-turn Prompt-Cache Auditor:** Simulates realistic `cacheReadInputTokens` vs `cacheWriteInputTokens` across turns and flags dynamic prefix leaks (ISO timestamps, UUIDs, reordered tool schemas) before `cachePoint` at `GET /_converse_local/stats` or `converse_local.cache_stats()`.

### 4. Record & replay CI cassettes (SigV4-scrubbed)

```bash
# Record once
converse-local serve --upstream http://127.0.0.1:11434/v1 --model qwen3:8b \
  --cassette-dir ./cassettes --cassette-mode record

# Replay deterministically in CI (fails with RFC 6901 JSON-pointer diff on request drift)
converse-local serve --cassette-dir ./cassettes --cassette-mode replay
```

## What `--strict-aws` catches locally

- Rejects `cachePoint` inside `toolConfig.tools` for Amazon Nova models.
- Flags `cachePoint` blocks below Bedrock minimum token thresholds (1,024 tokens for Claude Sonnet/Haiku, 4,096 for Opus).
- Catches unpaired `toolResult.toolUseId` references before hitting AWS.
- Warns when `guardrailConfig` is attached to multi-turn history without selective `guardContent` blocks.
- Handles full URL-encoded Application Inference Profile ARNs (`arn:aws:bedrock:.../...`).

## What's New in v0.3.3

- **Streaming & Protocol Fidelity:** Preserves interleaved parallel OpenAI `tool_calls` deltas without premature block flushing, aligns whitespace-only `<think>` tags between sync and stream paths, enforces post-loop dangling `toolUse` checks in `--strict-aws`, validates `toolResult.status`/`content`, and detects cyclic JSON Schemas.
- **Security & Resource Hardening:** Rejects `NaN`/`Infinity`, deeply nested JSON (`RecursionError`), invalid `Content-Length` headers, embedded credentials/query/link-local (`169.254.169.254`) upstream URLs, and legacy IPv4 loopback bypasses; caps upstream error bodies and SSE line sizes; replaces guardrail truncation with overlapping sliding-window scanning and rejects `{N}` / backreference ReDoS patterns.
- **Cassettes, Config & Chaos:** Broadens header secret scrubbing (token/secret/key/auth/cookie/session/csrf/password/credential), adds cross-process `fcntl.flock` cassette locking with stale-overwrite protection and `O_NOFOLLOW`, enforces strict TOML config types, and rejects unknown keys in `--inject-error` specs.

## What's New in v0.3.6

- **Non-conflicting Default Port (`8788`):** Changed the default bind port from `8787` to `8788` (including `Dockerfile`, `converse-local.example.toml`, and quickstart examples) so `converse-local` runs cleanly alongside `CallBrace` (`:8787`), `prefixbrace` (`:8790`), and local inference backends (`Ollama :11434`, `llama.cpp :8080`, `vLLM :8000`) with zero port collisions.

## Part of the Local-First AI Agent Stack

Built and maintained by **[gorbenborgen-maker](https://github.com/gorbenborgen-maker)** — all 7 tools are **Apache-2.0**, offline-first, zero-telemetry, and verified together in a single Python 3.10–3.13 environment with **zero dependency conflicts**.

<p align="center">
  <a href="https://github.com/gorbenborgen-maker">
    <img src="https://raw.githubusercontent.com/gorbenborgen-maker/gorbenborgen-maker/main/stack-architecture.svg" alt="Local-First AI Agent Stack Architecture" width="100%">
  </a>
</p>

### Why connect `converse-local` with the rest of the stack?

- **Rock-solid tool calling on small local models:** Point `converse-local` (`:8788`) at `CallBrace` (`:8787`) so malformed local-LLM JSON arguments, stray markdown fences, and runaway tool loops are repaired automatically before reaching your `boto3` client.
- **Catch Bedrock prompt-cache busts before AWS bills hit:** Place `prefixbrace` (`:8790`) in front of `converse-local` to audit prompt-prefix stability in real time and run `prefixbrace audit` directly on recorded `converse-local` VCR cassettes.
- **100% air-gapped CI regression gates:** Replay `converse-local` cassettes offline in GitHub Actions, gate pass-rate regressions statistically with `sigdiff`, and validate local GGUF quant upgrades with `quantbrace`.

```bash
# Install the entire stack in one clean venv (zero dependency conflicts)
pip install callbrace converse-local prefixbrace ctxhud sigdiff mcpbrace quantbrace

# Full local Bedrock stack with tool-call repair & KV-cache auditing
callbrace serve --upstream http://127.0.0.1:11434 --port 8787
converse-local serve --upstream http://127.0.0.1:8787/v1 --port 8788 --cassette-dir cassettes --cassette-mode record
prefixbrace proxy --upstream http://127.0.0.1:8788 --port 8790 --provider bedrock --trace trace.jsonl

# Audit recorded cassettes offline in CI (SARIF / JUnit)
prefixbrace audit cassettes/ --format sarif -o prefixbrace.sarif
```

| Project | Latest | Port / Mode | Role in the Stack |
| :--- | :---: | :---: | :--- |
| **[CallBrace](https://github.com/gorbenborgen-maker/callbrace)** | `v2.4.8` | `:8787` | OpenAI/Anthropic/Responses tool-call repair proxy, MCP schema diet & loop guard |
| **[converse-local](https://github.com/gorbenborgen-maker/converse-local)** *(this repo)* | `v0.3.6` | `:8788` | Local AWS Bedrock Converse / ConverseStream emulator, guardrails & VCR cassettes |
| **[prefixbrace](https://github.com/gorbenborgen-maker/prefixbrace)** | `v0.3.0` | `:8790 / CLI` | Runtime & CI prompt/KV-cache drift auditor (`PP001`–`PP012`, SARIF/JUnit) |
| **[ctxhud](https://github.com/gorbenborgen-maker/ctxhud)** | `v0.1.1` | `TUI / CLI` | Live terminal HUD, cache doctor, MCP bloat audit & HTML/SVG flamegraph |
| **[mcpbrace](https://github.com/gorbenborgen-maker/mcpbrace)** | `v1.0.0` | `stdio / CLI` | Zero-dependency sandbox, schema lockfile & policy firewall for local MCP servers |
| **[quantbrace](https://github.com/gorbenborgen-maker/quantbrace)** | `v1.0.0` | `CLI / CI` | Zero-dependency GGUF inspector & quantization-drift CI gate (JSON/tool/KL) |
| **[sigdiff](https://github.com/gorbenborgen-maker/sigdiff)** | `v1.0.0` | `CLI / CI` | Zero-dependency statistical CI regression gate (Wilson CI, McNemar, Bootstrap, SPRT) |

## License & Author

Apache-2.0. See `LICENSE` and `NOTICE`.

Built and maintained by [gorbenborgen-maker](https://github.com/gorbenborgen-maker).

### What's New in v0.3.0
- **Native Structured Outputs (`outputConfig.textFormat`) & Strict Tool Use (`toolSpec.strict: true`)**: Recursive `--strict-aws` JSON Schema validator (enforces `additionalProperties: false` on every object and flags unsupported strict keywords) plus automatic translation to OpenAI/Ollama `response_format` (`json_schema`) and `function.strict`.
- **Extended Thinking (`reasoningContent`, `signature`, `redactedContent`, `outputConfig.effort`)**: Translates upstream `reasoning_content` and `<think>...</think>` blocks into native Bedrock `reasoningContent` frames with deterministic signatures (sync & streaming), validates multi-turn assistant `signature` preservation under `--strict-aws`, and supports `mock_reasoning` / `mock_redacted_reasoning`.
- **Mid-Stream Output Guardrails (`streamProcessingMode: "sync" | "async"`)**: Evaluates model outputs against local `GuardrailPolicy` in both sync `/converse` and streaming `/converse-stream` (`sync` buffers unsafe text before flush; `async` streams live and intervenes mid-stream with `stopReason: "guardrail_intervened"` and `trace.guardrail.outputAssessments`) (`guardrail_intervened` responses are intentionally not recorded to VCR cassettes so local policy overrides do not pollute golden fixtures).

### What's New in v0.3.2
- **Streaming & Protocol Hardening**: Fixed closed `reasoningContent`/`text` block index reuse in `ConverseStream` SSE translation, buffered fragmented `tool_calls` deltas until `id`/`name` arrive, replaced regex `<think>` parsing with linear-time nested-tag splitting (eliminating `O(n²)` ReDoS), and enforced strict `toolUse`/`toolResult` turn-pairing and `reasoningContent` Smithy tagged-union validation under `--strict-aws`.
- **Guardrails & Security Hardening**: Output guardrails now inspect `reasoningContent` and `toolUse.input` in addition to plain text (sync & streaming `sync`/`async` with truncated-stream flush); PII matches route to `sensitiveInformationPolicy.piiEntities`; eager regex validation rejects ReDoS nested quantifiers; `CassetteStore` expands secret header scrubbing (`x-api-key`, `x-auth-token`, etc.), raises `CassetteCorruptError` on corrupt JSONL, and performs atomic `0600` temp-file updates with disk merge.
- **Operational Bounds & Hardening**: Added 16 MB request body limit (HTTP 413), bounded `captured_requests` and LRU-bounded `CacheAuditor`, `ipaddress`-based `_is_local_url` with `follow_redirects=False` and `http`/`https` scheme validation, single-shot mid-stream `latency_ms`, non-root `Dockerfile` with `HEALTHCHECK`, and read-only CI workflow permissions.
