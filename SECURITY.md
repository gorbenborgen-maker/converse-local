# Security Policy

## Supported Versions

Security fixes are applied to the latest `0.3.x` release of `converse-local`.

## Reporting a Vulnerability

Please report security issues privately by opening a GitHub Security Advisory at
<https://github.com/gorbenborgen-maker/converse-local/security/advisories/new>
rather than filing a public issue.

## Operational Security Guidance

- **Loopback by default**: `converse-local serve` binds to `127.0.0.1:8788` and has no built-in authentication. Avoid exposing `--host 0.0.0.0` or Docker port mappings on untrusted networks.
- **API keys**: Prefer `CONVERSE_LOCAL_API_KEY` over `--api-key` so secrets do not appear in shell history or process listings (`ps` / `/proc`). Keep local `converse-local.toml` files out of version control (listed in `.gitignore`).
- **Cassettes**: Cassette JSONL files scrub sensitive HTTP headers (`Authorization`, `x-amz-*`, cookies, tokens, keys, signatures, JWTs) and verify entry SHA-256 fingerprints on load, but request/response bodies are stored verbatim so deterministic replay works. Do not commit cassettes containing production secrets or PII.
