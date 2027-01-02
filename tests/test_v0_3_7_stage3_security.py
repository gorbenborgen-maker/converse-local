"""Stage 3 adversarial security regression tests for converse-local v0.3.7."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from converse_local.cassette import (
    CassetteCorruptError,
    CassetteStore,
    canonical_fingerprint,
    json_pointer_diff,
    rechunk_stream_events,
    scrub_headers,
)
from converse_local.chaos import make_http_error_response
from converse_local.cli import main as cli_main
from converse_local.config import RouteConfig, ServerConfig, load_config
from converse_local.eventstream import EventStreamError, decode_frames, encode_event
from converse_local.guardrails import GuardrailPolicy, evaluate_guardrail
from converse_local.pytest_plugin import ConverseLocalServer
from converse_local.server import _is_local_url, _normalize_upstream_url
from converse_local.translator import bedrock_to_openai_request, openai_to_bedrock_response
from converse_local.validator import BedrockValidationError, validate_converse_request


def test_ssrf_blocks_empty_creds_metadata_ips_and_does_not_leak_secret() -> None:
    # Empty credentials bypass
    for bad in ("http://@127.0.0.1:11434/v1", "http://:@127.0.0.1:11434/v1"):
        with pytest.raises(ValueError, match="embedded credentials"):
            _normalize_upstream_url(bad)

    # Embedded credentials with invalid scheme must NOT leak password in error text
    with pytest.raises(ValueError) as exc_info:
        _normalize_upstream_url("ftp://user:SUPER_SECRET_PASS@host.example.com:21")
    assert "SUPER_SECRET_PASS" not in str(exc_info.value)

    # Cloud metadata endpoints (legacy IPv4, IPv6 IMDS, Alibaba IMDS, GCP DNS)
    for bad_meta in (
        "http://169.254.169.254/latest/meta-data",
        "http://0251.0376.0251.0376/",
        "http://0xa9fea9fe/",
        "http://2852039166/",
        "http://[fe80::1]/",
        "http://[fe80::1%25eth0]/",
        "http://[fd00:ec2::254]/latest/meta-data",
        "http://100.100.100.200/latest/meta-data",
        "http://metadata.google.internal/computeMetadata/v1/",
    ):
        with pytest.raises(ValueError):
            _normalize_upstream_url(bad_meta)

    # Legitimate local and LAN upstreams remain allowed
    assert _normalize_upstream_url("http://127.0.0.1:11434").endswith("/v1/chat/completions")
    assert _normalize_upstream_url("http://localhost:8000/v1").endswith("/v1/chat/completions")
    assert _normalize_upstream_url("http://192.168.1.50:11434").endswith("/v1/chat/completions")


def test_is_local_url_treats_rfc1918_lan_as_local_to_avoid_proxy_leak() -> None:
    assert _is_local_url("http://127.0.0.1:11434/v1/chat/completions") is True
    assert _is_local_url("http://localhost:8000/v1/chat/completions") is True
    assert _is_local_url("http://192.168.1.50:11434/v1/chat/completions") is True
    assert _is_local_url("http://10.0.0.12:8000/v1/chat/completions") is True
    assert _is_local_url("https://api.openai.com/v1/chat/completions") is False
    assert _is_local_url("http://169.254.169.254/latest/meta-data") is False


def test_cross_origin_browser_csrf_rejected_while_local_allowed() -> None:
    cfg = ServerConfig(routes=[RouteConfig(model_pattern="*", mode="mock", mock_reply="ok")])
    with ConverseLocalServer(cfg) as srv:
        with httpx.Client(base_url=srv.endpoint_url, trust_env=False) as client:
            # Malicious cross-origin browser tab POST -> 403
            r_bad = client.post(
                "/model/claude/converse",
                headers={"Origin": "https://evil.example"},
                json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
            assert r_bad.status_code == 403

            # Normal client without Origin -> 200
            r_ok = client.post(
                "/model/claude/converse",
                json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
            assert r_ok.status_code == 200

            # Same-host localhost Origin -> 200
            r_local = client.post(
                "/model/claude/converse",
                headers={"Origin": "http://localhost:3000"},
                json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
            assert r_local.status_code == 200


def test_upstream_redirect_not_followed_and_nan_deep_json_rejected() -> None:
    state: dict[str, Any] = {"mode": "redirect", "hits": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            state["hits"].append(self.path)
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if state["mode"] == "redirect":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data")
                self.end_headers()
            elif state["mode"] == "nan":
                body = b'{"choices":[{"message":{"content":"x"}}],"bad":NaN}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif state["mode"] == "deep":
                body = (b'{"a":' * 5000) + b"1" + (b"}" * 5000)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        cfg = ServerConfig(
            routes=[
                RouteConfig(
                    model_pattern="*",
                    mode="bridge",
                    upstream_url=f"http://127.0.0.1:{port}/v1",
                )
            ]
        )
        with ConverseLocalServer(cfg) as srv:
            with httpx.Client(base_url=srv.endpoint_url, trust_env=False) as client:
                payload = {"messages": [{"role": "user", "content": [{"text": "hi"}]}]}
                for mode in ("redirect", "nan", "deep"):
                    state["mode"] = mode
                    resp = client.post("/model/claude/converse", json=payload)
                    assert resp.status_code == 424
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_cassette_unicode_line_sep_integrity_nan_recursion_and_symlink(tmp_path: Path) -> None:
    # 1. Unicode U+2028/U+2029 inside JSON string must round-trip cleanly without splitting JSONL
    store = CassetteStore(tmp_path)
    req = {"messages": [{"role": "user", "content": [{"text": "hello\u2028world\u2029!"}]}]}
    resp = {"output": {"message": {"role": "assistant", "content": [{"text": "ok\u2028done"}]}}}
    store.record("converse", "claude", req, resp)
    reloaded = CassetteStore(tmp_path)
    assert reloaded.get("converse", "claude", req) is not None

    # 2. Recording NaN fails cleanly
    with pytest.raises(ValueError):
        store.record("converse", "claude", {"x": float("nan")}, resp)

    # 3. Tampered fingerprint is rejected on load
    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    real_fp = canonical_fingerprint("converse", "claude", {"messages": [{"role": "user", "content": [{"text": "victim"}]}]})
    (tampered_dir / "converse_cassettes.jsonl").write_text(
        json.dumps(
            {
                "fingerprint": real_fp,
                "endpoint": "converse",
                "model_id": "claude",
                "request": {"fake": 1},
                "response": {"poison": True},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CassetteCorruptError, match="fingerprint mismatch"):
        CassetteStore(tampered_dir)

    # 4. NaN and deeply nested JSONL in cassette raise CassetteCorruptError
    nan_dir = tmp_path / "nan_cassette"
    nan_dir.mkdir()
    (nan_dir / "converse_cassettes.jsonl").write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(CassetteCorruptError):
        CassetteStore(nan_dir)

    deep_dir = tmp_path / "deep_cassette"
    deep_dir.mkdir()
    (deep_dir / "converse_cassettes.jsonl").write_text(
        ('{"a":' * 5000) + "1" + ("}" * 5000) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CassetteCorruptError):
        CassetteStore(deep_dir)

    # 5. Symlinked cassette file is rejected on POSIX
    if sys.platform != "win32":
        sym_dir = tmp_path / "sym_cassette"
        sym_dir.mkdir()
        target = tmp_path / "target.jsonl"
        target.write_text("", encoding="utf-8")
        os.symlink(target, sym_dir / "converse_cassettes.jsonl")
        with pytest.raises(CassetteCorruptError, match="symlink"):
            CassetteStore(sym_dir)


def test_cassette_diff_redacts_secrets_and_scrub_headers_expanded() -> None:
    diffs = json_pointer_diff(
        {"text": "my key is AKIAIOSFODNN7EXAMPLE and SSN 123-45-6789"},
        {"text": "other"},
    )
    joined = " ".join(diffs)
    assert "AKIAIOSFODNN7EXAMPLE" not in joined
    assert "123-45-6789" not in joined
    assert "[REDACTED]" in joined

    cleaned = scrub_headers(
        {
            "Content-Type": "application/json",
            "X-Custom-JWT": "eyJ...",
            "X-Client-Signature": "abc",
            "X-HMAC": "def",
            "X-Forwarded-Client-Cert": "cert",
            "X-Pwd": "secret",
        }
    )
    assert cleaned == {"Content-Type": "application/json"}


def test_guardrail_blocks_polynomial_redos_and_comment_stack_desync() -> None:
    for bad in ("a*a*a*a*a*b", ".*.*.*x", "(?:(?#comment)a+)+"):
        with pytest.raises(ValueError, match="ReDoS"):
            GuardrailPolicy(blocked_patterns=[bad])

    # Benign pattern with leading ']' in char class compiles and runs fast
    policy = GuardrailPolicy(blocked_patterns=[r"[]a-z]+"])
    t0 = time.monotonic()
    res = evaluate_guardrail(["hello"], policy)
    assert res.intervened is True
    assert time.monotonic() - t0 < 0.5


def test_validator_and_translator_handle_deep_schema_without_recursion_error() -> None:
    deep_schema = ('{"a":' * 5000) + "1" + ("}" * 5000)
    payload = {
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        "outputConfig": {
            "textFormat": {
                "type": "json_schema",
                "structure": {"jsonSchema": {"name": "s", "schema": deep_schema}},
            }
        },
    }
    with pytest.raises(BedrockValidationError):
        validate_converse_request("claude", payload)

    # Translator also handles deeply nested schema and tool arguments without crashing
    oai = bedrock_to_openai_request(payload, upstream_model="m")
    assert "response_format" not in oai

    resp = openai_to_bedrock_response(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "t1",
                                "type": "function",
                                "function": {"name": "f", "arguments": deep_schema},
                            }
                        ],
                    },
                }
            ]
        }
    )
    assert "_raw" in resp["output"]["message"]["content"][0]["toolUse"]["input"]


def test_config_cli_chaos_eventstream_and_rechunk_hardening(tmp_path: Path) -> None:
    # 1. RouteConfig repr hides upstream_api_key
    rc = RouteConfig(mode="bridge", upstream_url="http://127.0.0.1:11434", upstream_api_key="sk-SUPER-SECRET-999")
    assert "sk-SUPER-SECRET-999" not in repr(rc)
    assert "sk-SUPER-SECRET-999" not in repr(ServerConfig(routes=[rc]))

    # 2. Config rejects timeout_seconds > 3600 and CRLF in api key
    cfg_bad_to = tmp_path / "bad_to.toml"
    cfg_bad_to.write_text("timeout_seconds = 999999\n", encoding="utf-8")
    with pytest.raises(ValueError, match="timeout_seconds"):
        load_config(cfg_bad_to)

    cfg_bad_key = tmp_path / "bad_key.toml"
    cfg_bad_key.write_text(
        '[[routes]]\nmode = "bridge"\nupstream_url = "http://127.0.0.1:11434"\nupstream_api_key = "sk-abc\\r\\nX-Evil: 1"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="control characters"):
        load_config(cfg_bad_key)

    # 3. CLI rejects CRLF in --api-key
    assert (
        cli_main(["serve", "--upstream", "http://127.0.0.1:11434", "--api-key", "sk-1\r\nEvil: 1"])
        == 2
    )

    # 4. Chaos rejects CRLF in error_type
    with pytest.raises(ValueError, match="control characters"):
        make_http_error_response("ThrottlingException\r\nX-Injected: 1", "msg")

    # 5. EventStream enforces max_frames
    frame = encode_event("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "a"}})
    with pytest.raises(EventStreamError, match="exceeds maximum"):
        decode_frames(frame * 5, max_frames=3)

    # 6. rechunk_stream_events caps total emitted events
    huge_events = [
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": "a" * 100_005}}})
    ]
    with pytest.raises(ValueError, match="exceeds maximum"):
        rechunk_stream_events(huge_events, chunk_size=1)
