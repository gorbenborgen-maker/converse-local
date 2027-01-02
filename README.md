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

### 4. Record & replay CI cassettes (SigV4-scrubbed) + Stream Boundary Re-Chunking

```bash
# Record once
converse-local serve --upstream http://127.0.0.1:11434/v1 --model qwen3:8b \
  --cassette-dir ./cassettes --cassette-mode record

# Replay deterministically in CI (fails with RFC 6901 JSON-pointer diff on request drift)
converse-local serve --cassette-dir ./cassettes --cassette-mode replay

# Replay the same cassette with toolUse.input split into 4-char deltas (or exact offsets)
converse-local serve --cassette-dir ./cassettes --cassette-mode replay --replay-chunk-size 4
converse-local serve --cassette-dir ./cassettes --cassette-mode replay --replay-split-offsets 2,7,15
```

In `pytest`, switch boundaries dynamically on the same recorded cassette via `ConverseLocalServer.set_replay_boundaries`:

```python
srv.set_replay_boundaries(chunk_size=4)          # fixed N-character toolUse.input chunks
srv.set_replay_boundaries(split_offsets=[2, 7])  # exact character offsets
srv.set_replay_boundaries()                      # reset to original recorded boundaries
```

A ready-to-replay escape-boundary fixture splitting `\"`, `\n`, `\uXXXX`, and `\\` right after the backslash ships at `examples/fixtures/escape_boundary/converse_cassettes.jsonl`.

In `converse-local.toml`, set either `replay_chunk_size = 4` (integer `>= 1`) or `replay_split_offsets = [2, 7, 15]` (list of integers `>= 1`), not both. Re-chunking applies exclusively to contiguous `toolUse.input` deltas sharing the same `contentBlockIndex` (text and reasoning deltas are untouched), preserving a single `contentBlockStart`/`contentBlockStop` invocation and exact character-for-character JSON equality.

## What `--strict-aws` catches locally

- Rejects `cachePoint` inside `toolConfig.tools` for Amazon Nova models.
- Flags `cachePoint` blocks below Bedrock minimum token thresholds (1,024 tokens for Claude Sonnet/Haiku, 4,096 for Opus).
- Catches unpaired `toolResult.toolUseId` references before hitting AWS.
- Warns when `guardrailConfig` is attached to multi-turn history without selective `guardContent` blocks.
- Handles full URL-encoded Application Inference Profile ARNs (`arn:aws:bedrock:.../...`).

## What's New in v0.3.8

- **Standalone JSON Escape-Boundary Streaming Fixture (`examples/fixtures/escape_boundary/converse_cassettes.jsonl`):** Ships a ready-to-replay `ConverseStream` tool-call cassette whose `contentBlockDelta` (`toolUse.input`) frames split right after the backslash `\` across `\"`, `\n`, `\u003c`, mid-`\u00e9`, and `\\`, plus regression tests covering direct replay, exact `--replay-split-offsets`, 1-char `--replay-chunk-size 1`, and UTF-16 surrogate-pair escapes.
- **Test Compatibility Fix:** Fixed `upstream_model` keyword argument in `tests/test_v0_3_7_stage3_security.py`.

## What's New in v0.3.7

- **Replay-Time Stream Boundary Re-Chunking (`--replay-chunk-size`, `--replay-split-offsets`):** Record a streaming tool-call cassette once and replay the exact same `toolUse.input` JSON split across arbitrary `contentBlockDelta` boundaries — via CLI (`--replay-chunk-size 4` or `--replay-split-offsets 2,7,15`), `converse-local.toml` (`replay_chunk_size` / `replay_split_offsets`, mutually exclusive), or `ConverseLocalServer.set_replay_boundaries(chunk_size=..., split_offsets=...)` in pytest (reset with `set_replay_boundaries()`). Preserves a single `contentBlockStart`/`contentBlockStop` invocation and exact character-for-character JSON equality, making tiny shareable gateway bug repro fixtures trivial.
- **Hardening & Reliability:** Atomic thread-safe replay boundary updates and config isolation in `ConverseLocalServer`, strict JSONL cassette schema validation (`CassetteCorruptError`), cross-platform Windows `msvcrt` cassette locking with atomic persistence, pre-allocation body/SSE size guards, bounded streaming buffers, incremental `async` output guardrail scanning, and strict unknown-key TOML validation.

## What's New in v0.3.6

- **Non-conflicting Default Port (`8788`):** Changed the default bind port from `8787` to `8788` (including `Dockerfile`, `converse-local.example.toml`, and quickstart examples) so `converse-local` runs cleanly alongside `CallBrace` (`:8787`), `prefixbrace` (`:8790`), and local inference backends (`Ollama :11434`, `llama.cpp :8080`, `vLLM :8000`) with zero port collisions.

## What's New in v0.3.3

- **Streaming & Protocol Fidelity:** Preserves interleaved parallel OpenAI `tool_calls` deltas without premature block flushing, aligns whitespace-only `<think>` tags between sync and stream paths, enforces post-loop dangling `toolUse` checks in `--strict-aws`, validates `toolResult.status`/`content`, and detects cyclic JSON Schemas.
- **Security & Resource Hardening:** Rejects `NaN`/`Infinity`, deeply nested JSON (`RecursionError`), invalid `Content-Length` headers, embedded credentials/query/link-local (`169.254.169.254`) upstream URLs, and legacy IPv4 loopback bypasses; caps upstream error bodies and SSE line sizes; replaces guardrail truncation with overlapping sliding-window scanning and rejects `{N}` / backreference ReDoS patterns.
- **Cassettes, Config & Chaos:** Broadens header secret scrubbing (token/secret/key/auth/cookie/session/csrf/password/credential), adds cross-process `fcntl.flock` cassette locking with stale-overwrite protection and `O_NOFOLLOW`, enforces strict TOML config types, and rejects unknown keys in `--inject-error` specs.

### Earlier Releases

- **v0.3.2:** Fixed closed `reasoningContent`/`text` block index reuse in `ConverseStream` SSE translation, buffered fragmented `tool_calls` deltas until `id`/`name` arrive, linear-time nested `<think>` splitting, output guardrails on `reasoningContent`/`toolUse.input`, PII entity routing, `CassetteCorruptError`, 16 MB request body limit (HTTP 413), LRU-bounded `CacheAuditor`, and non-root `Dockerfile`.
- **v0.3.0:** Added native Structured Outputs (`outputConfig.textFormat`) & Strict Tool Use (`toolSpec.strict: true`), Extended Thinking (`reasoningContent`, `signature`, `redactedContent`, `outputConfig.effort`), and mid-stream output guardrails (`streamProcessingMode: "sync" | "async"`).

## Part of the Local-First AI Agent Stack

Built and maintained by **[gorbenborgen-maker](https://github.com/gorbenborgen-maker)** — all 7 tools are **Apache-2.0**, offline-first, zero-telemetry, and verified together in a single Python 3.10–3.13 environment with **zero dependency conflicts**.

<p align="center">
  <a href="https://github.com/gorbenborgen-maker">
    <img src="https://raw.githubusercontent.com/gorbenborgen-maker/gorbenborgen-maker/main/stack-architecture.svg?v=2" alt="Local-First AI Agent Stack Architecture" width="100%">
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
| **[converse-local](https://github.com/gorbenborgen-maker/converse-local)** *(this repo)* | `v0.3.8` | `:8788` | Local AWS Bedrock Converse / ConverseStream emulator, guardrails & VCR cassettes |
| **[prefixbrace](https://github.com/gorbenborgen-maker/prefixbrace)** | `v0.3.0` | `:8790 / CLI` | Runtime & CI prompt/KV-cache drift auditor (`PP001`–`PP012`, SARIF/JUnit) |
| **[ctxhud](https://github.com/gorbenborgen-maker/ctxhud)** | `v0.1.1` | `TUI / CLI` | Live terminal HUD, cache doctor, MCP bloat audit & HTML/SVG flamegraph |
| **[mcpbrace](https://github.com/gorbenborgen-maker/mcpbrace)** | `v1.0.2` | `stdio / CLI` | Zero-dependency sandbox, schema lockfile & policy firewall for local MCP servers |
| **[quantbrace](https://github.com/gorbenborgen-maker/quantbrace)** | `v1.0.0` | `CLI / CI` | Zero-dependency GGUF inspector & quantization-drift CI gate (JSON/tool/KL) |
| **[sigdiff](https://github.com/gorbenborgen-maker/sigdiff)** | `v1.0.0` | `CLI / CI` | Zero-dependency statistical CI regression gate (Wilson CI, McNemar, Bootstrap, SPRT) |

## Security Notes

- **Loopback by default**: `converse-local serve` binds to `127.0.0.1:8788` with no built-in authentication and rejects cross-origin browser `Origin` headers. Avoid binding `--host 0.0.0.0` (or exposing Docker port `8788`) on untrusted networks.
- **API keys**: Set `CONVERSE_LOCAL_API_KEY` in your environment instead of passing `--api-key` on the command line (which can appear in shell history and process listings). Keep local `converse-local.toml` files out of Git (listed in `.gitignore`).
- **Cassettes**: HTTP auth/SigV4/token/JWT/signature headers are scrubbed and entry SHA-256 fingerprints are verified on load (with `O_NOFOLLOW` and size limits), but request and response bodies are stored verbatim for deterministic replay. Do not commit cassettes containing production secrets or PII.
- **Reporting**: See [SECURITY.md](SECURITY.md) for responsible disclosure.

## License & Author

Apache-2.0. See `LICENSE` and `NOTICE`.

Built and maintained by [gorbenborgen-maker](https://github.com/gorbenborgen-maker).
