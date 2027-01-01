"""Regression and security hardening tests for v0.3.3."""

from __future__ import annotations

import asyncio
import json
import struct
import tempfile
import unittest
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from converse_local.cache_audit import CacheAuditor
from converse_local.cassette import CassetteStore, scrub_headers
from converse_local.chaos import MAX_LATENCY_MS, parse_inject_spec
from converse_local.cli import main as cli_main
from converse_local.config import ChaosRule, GuardrailPolicy, RouteConfig, ServerConfig, load_config
from converse_local.eventstream import EventStreamError, decode_frames, encode_frame, encode_headers
from converse_local.guardrails import evaluate_guardrail
from converse_local.server import (
    MAX_REQUEST_BODY_BYTES,
    _is_local_url,
    _iter_bounded_sse_lines,
    _normalize_upstream_url,
    create_app,
)
from converse_local.translator import (
    _split_think_tags,
    iter_openai_sse_to_bedrock_events,
)
from converse_local.validator import BedrockValidationError, validate_converse_request


async def _asgi_req(
    app,
    method: str,
    path: str,
    json_body: dict | None = None,
    *,
    content: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        if method == "GET":
            return await client.get(path, headers=headers)
        if content is not None:
            return await client.post(path, content=content, headers=headers)
        return await client.post(path, json=json_body, headers=headers)


async def _collect_sse(lines: list[str]) -> list[tuple[str, dict]]:
    async def _gen() -> AsyncIterator[str]:
        for line in lines:
            yield line

    return [ev async for ev in iter_openai_sse_to_bedrock_events(_gen())]


class TestV033Hardening(unittest.TestCase):
    def test_interleaved_parallel_tool_calls_without_premature_flush(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","function":{"name":"fn_a","arguments":"{\\"x\\":"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","function":{"name":"fn_b","arguments":"{\\"y\\":"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":"2}"}}]}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]
        events = asyncio.run(_collect_sse(lines))
        starts = [p for t, p in events if t == "contentBlockStart"]
        self.assertEqual(len(starts), 2)
        names = [s["start"]["toolUse"]["name"] for s in starts]
        self.assertEqual(names, ["fn_a", "fn_b"])

        # Collect concatenated input per block index
        inputs_by_idx: dict[int, str] = {}
        for t, p in events:
            if t == "contentBlockDelta" and "toolUse" in p["delta"]:
                idx = p["contentBlockIndex"]
                inputs_by_idx[idx] = inputs_by_idx.get(idx, "") + p["delta"]["toolUse"]["input"]
        self.assertEqual(json.loads(inputs_by_idx[starts[0]["contentBlockIndex"]]), {"x": 1})
        self.assertEqual(json.loads(inputs_by_idx[starts[1]["contentBlockIndex"]]), {"y": 2})

    def test_whitespace_only_think_tag_sync_stream_parity(self) -> None:
        r_sync, t_sync = _split_think_tags("<think>   \n  </think>Final answer")
        self.assertEqual(r_sync, "")
        self.assertEqual(t_sync, "Final answer")

        lines = [
            'data: {"choices":[{"delta":{"content":"<think>   "}}]}',
            'data: {"choices":[{"delta":{"content":"\\n  </think>Final answer"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]
        events = asyncio.run(_collect_sse(lines))
        reasoning_deltas = [
            p["delta"]["reasoningContent"]["text"]
            for t, p in events
            if t == "contentBlockDelta" and "reasoningContent" in p["delta"]
        ]
        text_deltas = [
            p["delta"]["text"]
            for t, p in events
            if t == "contentBlockDelta" and "text" in p["delta"]
        ]
        self.assertEqual(reasoning_deltas, [])
        self.assertEqual("".join(text_deltas), "Final answer")

    def test_dangling_tool_use_on_final_assistant_turn_strict_mode(self) -> None:
        payload = {
            "messages": [
                {"role": "user", "content": [{"text": "check weather"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"toolUse": {"toolUseId": "tu_1", "name": "weather", "input": {}}}
                    ],
                },
            ]
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("claude", payload, strict=True)

        # Non-strict mode emits a warning instead of raising
        res = validate_converse_request("claude", payload, strict=False)
        self.assertTrue(any("tu_1" in w for w in res.warnings))

    def test_tool_result_status_and_content_validation(self) -> None:
        bad_status = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"toolUse": {"toolUseId": "t1", "name": "f", "input": {}}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": "t1",
                                "status": "ok",
                                "content": [{"text": "done"}],
                            }
                        }
                    ],
                },
            ]
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("claude", bad_status, strict=False)

        bad_content = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"toolUse": {"toolUseId": "t1", "name": "f", "input": {}}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": "t1",
                                "status": "success",
                                "content": "not-a-list",
                            }
                        }
                    ],
                },
            ]
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("claude", bad_content, strict=False)

    def test_cyclic_json_schema_detection_and_non_dict_guard_content(self) -> None:
        cyclic: dict = {"type": "object", "properties": {}}
        cyclic["properties"]["self"] = cyclic
        payload = {
            "toolConfig": {
                "tools": [
                    {"toolSpec": {"name": "loop", "strict": True, "inputSchema": {"json": cyclic}}}
                ]
            },
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("claude", payload, strict=True)

        # Non-dict guardContent must not satisfy selective guardContent check
        gc_payload = {
            "guardrailConfig": {"guardrailIdentifier": "g1", "guardrailVersion": "1"},
            "messages": [
                {"role": "user", "content": [{"guardContent": "invalid-str"}]},
                {"role": "assistant", "content": [{"text": "ok"}]},
                {"role": "user", "content": [{"text": "next"}]},
            ],
        }
        res = validate_converse_request("claude", gc_payload, strict=False)
        self.assertTrue(any("guardContent" in w for w in res.warnings))

    def test_guardrail_quantifier_n_and_backreference_redos_rejected(self) -> None:
        for pat in (r"(a+){2}", r"(a+)\1", r"(a+)\\\1", r"(?P<g>a+)(?P=g)"):
            with self.assertRaises(ValueError, msg=f"Failed to reject {pat!r}"):
                evaluate_guardrail(["aa"], GuardrailPolicy(blocked_patterns=[pat]))
        # Literal backslash followed by digit '1' is NOT a backreference and remains allowed
        res = evaluate_guardrail(["a\\1"], GuardrailPolicy(blocked_patterns=[r"a\\1"]))
        self.assertTrue(res.intervened)

    def test_guardrail_sliding_window_detects_tail_past_200k_and_boundary_overlap(self) -> None:
        policy = GuardrailPolicy(blocked_terms=["SECRET_TAIL_TOKEN"])
        # Placed well past the 200,000-char mark
        big_text = ("x" * 210_000) + " SECRET_TAIL_TOKEN"
        res = evaluate_guardrail([big_text], policy)
        self.assertTrue(res.intervened)

        # Placed straddling the 200,000-char window boundary
        boundary_text = ("y" * 199_995) + "SECRET_TAIL_TOKEN" + ("z" * 1000)
        res2 = evaluate_guardrail([boundary_text], policy)
        self.assertTrue(res2.intervened)

    def test_json_body_recursion_error_nan_infinity_and_bad_content_length(self) -> None:
        app = create_app()

        # Deeply nested JSON -> 400 (not 500 RecursionError)
        deep = (b'{"a":' * 2500) + b"1" + (b"}" * 2500)
        r_deep = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse",
                content=deep,
                headers={"content-type": "application/json"},
            )
        )
        self.assertEqual(r_deep.status_code, 400)

        # NaN / Infinity rejected with 400
        for bad_json in (b'{"temperature": NaN}', b'{"temperature": Infinity}', b'{"x": -Infinity}'):
            r = asyncio.run(
                _asgi_req(
                    app,
                    "POST",
                    "/model/claude/converse",
                    content=bad_json,
                    headers={"content-type": "application/json"},
                )
            )
            self.assertEqual(r.status_code, 400)

        # Non-integer and negative Content-Length rejected with 400
        for bad_cl in ("abc", "-5"):
            r = asyncio.run(
                _asgi_req(
                    app,
                    "POST",
                    "/model/claude/converse",
                    content=b"{}",
                    headers={"content-length": bad_cl},
                )
            )
            self.assertEqual(r.status_code, 400)

    def test_real_streamed_body_over_16mb_without_content_length_returns_413(self) -> None:
        app = create_app()

        async def _send_chunked_over_limit() -> int:
            chunk = b"a" * (1024 * 1024)
            chunks_sent = 0
            total_chunks = (MAX_REQUEST_BODY_BYTES // len(chunk)) + 2

            async def receive() -> dict:
                nonlocal chunks_sent
                if chunks_sent < total_chunks:
                    chunks_sent += 1
                    return {
                        "type": "http.request",
                        "body": chunk,
                        "more_body": chunks_sent < total_chunks,
                    }
                return {"type": "http.request", "body": b"", "more_body": False}

            status_code = 0

            async def send(message: dict) -> None:
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/model/claude/converse",
                "raw_path": b"/model/claude/converse",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
            await app(scope, receive, send)
            return status_code

        self.assertEqual(asyncio.run(_send_chunked_over_limit()), 413)

    def test_apply_guardrail_non_list_content_returns_400(self) -> None:
        app = create_app()
        r = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/guardrail/gr-1/version/1/apply",
                {"source": "INPUT", "content": "not-a-list"},
            )
        )
        self.assertEqual(r.status_code, 400)

    def test_scrub_headers_substring_matching(self) -> None:
        cleaned = scrub_headers(
            {
                "X-Custom-Session-Id": "sess_1",
                "X-CSRF-Protection": "tok_2",
                "X-Proxy-Token": "tok_3",
                "X-User-Password": "pw",
                "X-My-Credential": "cred",
                "X-Bearer-Header": "br",
                "X-Private-Key": "k",
                "Content-Type": "application/json",
                "User-Agent": "boto3",
            }
        )
        self.assertEqual(
            cleaned,
            {"Content-Type": "application/json", "User-Agent": "boto3"},
        )

    def test_cassette_multi_instance_update_preserves_fresher_disk_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            p1 = {"messages": [{"role": "user", "content": [{"text": "one"}]}]}
            p2 = {"messages": [{"role": "user", "content": [{"text": "two"}]}]}

            store_a = CassetteStore(cdir)
            store_a.record("converse", "claude", p1, {"v": 1})
            store_a.record("converse", "claude", p2, {"v": 1})

            # store_b loads both and updates p2 -> {"v": 99} on disk
            store_b = CassetteStore(cdir)
            store_b.record("converse", "claude", p2, {"v": 99})

            # store_a still has stale p2={"v": 1} in memory; updating p1 must NOT clobber p2={"v": 99}
            store_a.record("converse", "claude", p1, {"v": 2})

            store_c = CassetteStore(cdir)
            self.assertEqual(store_c.get("converse", "claude", p1).response, {"v": 2})
            self.assertEqual(store_c.get("converse", "claude", p2).response, {"v": 99})

    def test_load_config_strict_types_nan_inf_and_cli_type_error(self) -> None:
        bad_configs = [
            "port = true\n",
            "host = 123\n",
            'strict_aws = "yes"\n',
            "timeout_seconds = nan\n",
            "timeout_seconds = inf\n",
            "max_captured_requests = false\n",
            'routes = "not-a-list"\n',
            'guardrail = "not-a-table"\n',
            '[guardrail]\nblocked_terms = "single-string"\n',
            '[guardrail]\nblock_pii = "true"\n',
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, body in enumerate(bad_configs):
                cfg_path = Path(td) / f"bad_{idx}.toml"
                cfg_path.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Failed to reject: {body!r}"):
                    load_config(cfg_path)
            rc = cli_main(["serve", "--config", str(Path(td) / "bad_0.toml")])
            self.assertEqual(rc, 2)

    def test_cache_auditor_null_json_fields_do_not_crash(self) -> None:
        auditor = CacheAuditor()
        out = auditor.evaluate(
            "claude",
            {
                "toolConfig": {"tools": None},
                "system": None,
                "messages": [{"role": "user", "content": None}],
            },
        )
        self.assertEqual(out.cache_read_tokens, 0)
        self.assertEqual(out.cache_write_tokens, 0)

    def test_parse_inject_spec_strict_validation_and_http429_prefix(self) -> None:
        r1 = parse_inject_spec("http429:after=1:hits=2:casing=PASCAL")
        self.assertEqual(r1.error_type, "ThrottlingException")
        self.assertEqual(r1.http_status, 429)
        self.assertEqual(r1.after_chunks, 1)
        self.assertEqual(r1.remaining_hits, 2)
        self.assertEqual(r1.casing, "pascal")

        for bad in (
            "throttlingException:typo=1",
            "throttlingException::after=1",
            "throttlingException:bare_segment",
            f"throttlingException:latency={MAX_LATENCY_MS + 1}",
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject: {bad!r}"):
                parse_inject_spec(bad)

    def test_ssrf_legacy_ipv4_trailing_dot_link_local_and_creds_rejected(self) -> None:
        self.assertTrue(_is_local_url("http://localhost.:11434/v1"))
        self.assertTrue(_is_local_url("http://127.1:11434/v1"))
        self.assertTrue(_is_local_url("http://0x7f000001:11434/v1"))
        self.assertTrue(_is_local_url("http://2130706433:11434/v1"))

        for bad_url in (
            "http://user:pass@127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1?foo=bar",
            "http://127.0.0.1:11434/v1?",
            "http://127.0.0.1:11434/v1#frag",
            "http://127.0.0.1:11434/v1#",
            "http://169.254.169.254/latest/meta-data",
            "http://[::ffff:169.254.169.254]/latest/meta-data",
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject: {bad_url!r}"):
                _normalize_upstream_url(bad_url)

    def test_bounded_sse_line_limit_and_truncated_sync_buf_after_chunks(self) -> None:
        class _FakeResp:
            async def aiter_bytes(self) -> AsyncIterator[bytes]:
                yield b"data: " + (b"x" * 2048)

        async def _consume() -> list[str]:
            return [line async for line in _iter_bounded_sse_lines(_FakeResp(), max_line_bytes=512)]

        with self.assertRaises(ValueError):
            asyncio.run(_consume())

        # Truncated sync_buf flush still enforces mid_err.after_chunks > 0
        cfg = ServerConfig(
            routes=[RouteConfig(mode="mock", mock_reply="alpha beta gamma delta epsilon")],
            guardrail_policy=GuardrailPolicy(blocked_terms=["never-matched"]),
            chaos_rules=[
                ChaosRule(error_type="throttlingException", after_chunks=2, remaining_hits=1)
            ],
        )
        app = create_app(cfg)
        r = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse-stream",
                {
                    "guardrailConfig": {
                        "guardrailIdentifier": "g1",
                        "guardrailVersion": "1",
                        "streamProcessingMode": "sync",
                    },
                    "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                },
            )
        )
        self.assertEqual(r.status_code, 200)
        frames = decode_frames(r.content)
        self.assertEqual(frames[-1].message_type, "exception")

    def test_eventstream_empty_header_name_rejected(self) -> None:
        with self.assertRaises(EventStreamError):
            encode_headers({"": "val"})

        # Craft a frame with valid CRCs but a 0-length header name
        raw_hdr = struct.pack("!BBH", 0, 7, 1) + b"x"
        total_len = 12 + len(raw_hdr) + 4
        import zlib

        prelude_no_crc = struct.pack("!II", total_len, len(raw_hdr))
        prelude = prelude_no_crc + struct.pack("!I", zlib.crc32(prelude_no_crc) & 0xFFFFFFFF)
        body = prelude + raw_hdr
        frame = body + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
        with self.assertRaises(EventStreamError):
            decode_frames(frame)

        # Sanity check normal encode_frame still works
        ok = encode_frame({":event-type": "ping"}, b"{}")
        self.assertEqual(decode_frames(ok)[0].event_type, "ping")


if __name__ == "__main__":
    unittest.main()
