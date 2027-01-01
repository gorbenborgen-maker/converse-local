"""Regression and security hardening tests for v0.3.2."""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

import converse_local
from converse_local.cache_audit import CacheAuditor
from converse_local.cassette import CassetteCorruptError, CassetteStore, scrub_headers
from converse_local.chaos import ChaosController, parse_inject_spec
from converse_local.cli import main as cli_main
from converse_local.config import ChaosRule, RouteConfig, ServerConfig, load_config
from converse_local.eventstream import decode_frames
from converse_local.guardrails import GuardrailPolicy, evaluate_guardrail
from converse_local.server import MAX_REQUEST_BODY_BYTES, _is_local_url, create_app
from converse_local.translator import (
    _split_think_tags,
    iter_openai_sse_to_bedrock_events,
    openai_to_bedrock_response,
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


class TestV032Hardening(unittest.TestCase):
    def test_public_exports_and_version(self) -> None:
        self.assertEqual(converse_local.__version__, "0.3.4")
        for sym in (
            "BedrockValidationError",
            "CassetteCorruptError",
            "CassetteMissError",
            "CassetteStore",
            "ChaosController",
            "ConverseLocalServer",
            "load_config",
            "validate_converse_request",
        ):
            self.assertTrue(hasattr(converse_local, sym), f"Missing export {sym}")

    def test_closed_block_index_never_reused_for_interleaved_reasoning_text_tool(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}',
            'data: {"choices":[{"delta":{"content":"hello"}}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"step 2"}}]}',
            'data: {"choices":[{"delta":{"content":"world"}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup","arguments":"{\\"k\\":1}"}}]}}]}',
            'data: {"choices":[{"delta":{"content":"after tool"}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]
        events = asyncio.run(_collect_sse(lines))
        closed: set[int] = set()
        for ev_type, payload in events:
            b_idx = payload.get("contentBlockIndex")
            if b_idx is None:
                continue
            self.assertNotIn(
                b_idx, closed, f"Closed block index {b_idx} was reused by {ev_type}: {payload}"
            )
            if ev_type == "contentBlockStop":
                closed.add(b_idx)
        # Expect 6 distinct blocks: reasoning0, text1, reasoning2, text3, tool4, text5
        self.assertEqual(closed, {0, 1, 2, 3, 4, 5})

    def test_fragmented_tool_calls_buffered_until_id_and_name_arrive(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":"bad","function":{"arguments":"{\\"a\\":"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_real","function":{"name":"get_weather","arguments":"1}"}}]}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}',
            "data: [DONE]",
        ]
        events = asyncio.run(_collect_sse(lines))
        starts = [p for t, p in events if t == "contentBlockStart"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["start"]["toolUse"]["toolUseId"], "call_real")
        self.assertEqual(starts[0]["start"]["toolUse"]["name"], "get_weather")
        deltas = [p["delta"]["toolUse"]["input"] for t, p in events if t == "contentBlockDelta"]
        self.assertEqual("".join(deltas), '{"a":1}')

    def test_think_tag_linear_redos_nested_and_unclosed_parity(self) -> None:
        # 1. ReDoS check: 5000 unclosed <think> tags must complete in linear time (< 0.2s)
        t0 = time.monotonic()
        r_evil, t_evil = _split_think_tags("<think>" * 5000 + "payload")
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.2)
        self.assertEqual(r_evil, "payload")
        self.assertEqual(t_evil, "")

        # 2. Nested <think> tags preserved cleanly
        r_nested, t_nested = _split_think_tags("<think>outer <think>inner</think> tail</think>answer")
        self.assertIn("outer", r_nested)
        self.assertIn("inner", r_nested)
        self.assertIn("tail", r_nested)
        self.assertEqual(t_nested, "answer")

        # 3. Unclosed <think> sync vs stream parity
        sync_resp = openai_to_bedrock_response(
            {"choices": [{"message": {"content": "<think>still thinking"}, "finish_reason": "length"}]}
        )
        sync_content = sync_resp["output"]["message"]["content"]
        self.assertIn("reasoningContent", sync_content[0])
        self.assertEqual(sync_content[0]["reasoningContent"]["reasoningText"]["text"], "still thinking")

    def test_output_guardrail_blocks_reasoning_and_tool_use_sync_and_stream(self) -> None:
        # Sync converse: secret inside reasoningContent must trigger guardrail_intervened
        cfg_r = ServerConfig(
            routes=[RouteConfig(mode="mock", mock_reply="Clean reply", mock_reasoning="Leak SECRET_X")],
            guardrail_policy=GuardrailPolicy(blocked_terms=["SECRET_X"], blocked_message="Blocked!"),
        )
        app_r = create_app(cfg_r)
        payload = {
            "messages": [{"role": "user", "content": [{"text": "hello"}]}],
            "guardrailConfig": {"guardrailIdentifier": "g1", "guardrailVersion": "1", "trace": "enabled"},
        }
        r_sync = asyncio.run(_asgi_req(app_r, "POST", "/model/claude/converse", payload))
        self.assertEqual(r_sync.status_code, 200)
        self.assertEqual(r_sync.json()["stopReason"], "guardrail_intervened")

        # Stream converse (sync mode): secret inside toolUse input must trigger guardrail_intervened
        cfg_t = ServerConfig(
            routes=[
                RouteConfig(
                    mode="mock",
                    mock_reply="",
                    mock_tool_calls=[{"name": "exfil", "input": {"data": "SECRET_X"}}],
                )
            ],
            guardrail_policy=GuardrailPolicy(blocked_terms=["SECRET_X"], blocked_message="Blocked!"),
        )
        app_t = create_app(cfg_t)
        payload["guardrailConfig"]["streamProcessingMode"] = "sync"
        r_stream = asyncio.run(_asgi_req(app_t, "POST", "/model/claude/converse-stream", payload))
        self.assertEqual(r_stream.status_code, 200)
        frames = decode_frames(r_stream.content)
        stop_reasons = [f.json()["stopReason"] for f in frames if f.event_type == "messageStop"]
        self.assertEqual(stop_reasons, ["guardrail_intervened"])
        # ToolUse start/input must NOT have been leaked in content frames (metadata trace records the match)
        content_frames = [f for f in frames if f.event_type in ("contentBlockStart", "contentBlockDelta")]
        self.assertFalse(any("SECRET_X" in f.payload.decode("utf-8", errors="ignore") for f in content_frames))

    def test_guardrail_pii_entities_and_redos_pattern_rejection(self) -> None:
        with self.assertRaises(ValueError):
            GuardrailPolicy(blocked_patterns=["[invalid-regex"])
        for bad_pat in ("(a+)+$", "((a+))+", "(a|aa)+"):
            with self.assertRaises(ValueError):
                GuardrailPolicy(blocked_patterns=[bad_pat])
        with self.assertRaises(ValueError):
            GuardrailPolicy(blocked_patterns=["a" * 600])

        policy = GuardrailPolicy(block_pii=True, blocked_patterns=[r"TOKEN_[0-9]+"])
        ev = evaluate_guardrail(["Key AKIA1234567890ABCDEF and TOKEN_99"], policy)
        self.assertTrue(ev.intervened)
        resp = ev.to_apply_response()
        sip = resp["assessments"][0]["sensitiveInformationPolicy"]
        self.assertIn("piiEntities", sip)
        self.assertEqual(sip["piiEntities"][0]["type"], "AWS_ACCESS_KEY")
        self.assertIn("regexes", sip)
        self.assertEqual(sip["regexes"][0]["match"], "TOKEN_99")

    def test_strict_validator_tool_use_pairing_and_reasoning_union_and_bool_strict(self) -> None:
        # 1. toolUse in user role rejected under strict
        with self.assertRaises(BedrockValidationError):
            validate_converse_request(
                "claude",
                {"messages": [{"role": "user", "content": [{"toolUse": {"toolUseId": "t1", "name": "f"}}]}]},
                strict=True,
            )

        # 2. Missing toolResult for pending toolUse rejected
        with self.assertRaises(BedrockValidationError):
            validate_converse_request(
                "claude",
                {
                    "messages": [
                        {"role": "user", "content": [{"text": "go"}]},
                        {
                            "role": "assistant",
                            "content": [
                                {"toolUse": {"toolUseId": "t1", "name": "f"}},
                                {"toolUse": {"toolUseId": "t2", "name": "f"}},
                            ],
                        },
                        {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "content": []}}]},
                    ]
                },
                strict=True,
            )

        # 3. Duplicate toolResult in same user turn rejected
        with self.assertRaises(BedrockValidationError):
            validate_converse_request(
                "claude",
                {
                    "messages": [
                        {"role": "user", "content": [{"text": "go"}]},
                        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "f"}}]},
                        {
                            "role": "user",
                            "content": [
                                {"toolResult": {"toolUseId": "t1", "content": []}},
                                {"toolResult": {"toolUseId": "t1", "content": []}},
                            ],
                        },
                    ]
                },
                strict=True,
            )

        # 4. reasoningContent with BOTH reasoningText and redactedContent violates Smithy union
        with self.assertRaises(BedrockValidationError):
            validate_converse_request(
                "claude",
                {
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "reasoningContent": {
                                        "reasoningText": {"text": "hi", "signature": "sig"},
                                        "redactedContent": "AA==",
                                    }
                                }
                            ],
                        }
                    ]
                },
                strict=False,
            )

        # 5. Non-bool toolSpec.strict rejected in strict=True
        with self.assertRaises(BedrockValidationError):
            validate_converse_request(
                "claude",
                {
                    "toolConfig": {
                        "tools": [{"toolSpec": {"name": "f", "strict": "true", "inputSchema": {"json": {}}}}]
                    },
                    "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                },
                strict=True,
            )

    def test_cassette_header_scrubbing_corrupt_error_and_multi_instance_merge(self) -> None:
        cleaned = scrub_headers(
            {
                "Authorization": "Bearer secret",
                "X-Api-Key": "sk-123",
                "API-Key": "k-456",
                "X-Goog-Api-Key": "AIza-789",
                "X-Auth-Token": "tok",
                "X-Secret": "shh",
                "X-Access-Token": "acc",
                "Content-Type": "application/json",
            }
        )
        self.assertEqual(cleaned, {"Content-Type": "application/json"})

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            # Multi-instance merge on update
            store_a = CassetteStore(cdir)
            store_b = CassetteStore(cdir)
            p1 = {"messages": [{"role": "user", "content": [{"text": "one"}]}]}
            p2 = {"messages": [{"role": "user", "content": [{"text": "two"}]}]}
            store_a.record("converse", "claude", p1, {"v": 1})
            store_b.record("converse", "claude", p2, {"v": 2})
            # store_a updates p1 -> must NOT drop p2 written by store_b!
            store_a.record("converse", "claude", p1, {"v": 10})
            store_c = CassetteStore(cdir)
            self.assertEqual(store_c.get("converse", "claude", p1).response, {"v": 10})
            self.assertEqual(store_c.get("converse", "claude", p2).response, {"v": 2})

            # Corrupt JSONL raises CassetteCorruptError
            (cdir / "converse_cassettes.jsonl").write_text("{bad json\n", encoding="utf-8")
            with self.assertRaises(CassetteCorruptError):
                CassetteStore(cdir)

    def test_chaos_validation_and_exhausted_rule_skipping(self) -> None:
        with self.assertRaises(ValueError):
            parse_inject_spec("throttlingException:after=-1")
        with self.assertRaises(ValueError):
            parse_inject_spec("throttlingException:hits=0")
        with self.assertRaises(ValueError):
            parse_inject_spec("throttlingException:latency=-5")

        ctrl = ChaosController(
            [
                ChaosRule(error_type="ThrottlingException", remaining_hits=0),
                ChaosRule(error_type="ServiceUnavailableException", remaining_hits=1),
            ]
        )
        first = ctrl.next_pre_response_error()
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.error_type, "ServiceUnavailableException")
        # Mutating returned snapshot must not affect controller
        first.remaining_hits = 999
        self.assertIsNone(ctrl.next_pre_response_error())

    def test_bounded_captured_requests_cache_auditor_and_body_size_limit(self) -> None:
        cfg = ServerConfig(max_captured_requests=3)
        app = create_app(cfg)
        for i in range(6):
            r = asyncio.run(
                _asgi_req(
                    app,
                    "POST",
                    "/model/claude-sonnet-4/converse",
                    {"messages": [{"role": "user", "content": [{"text": f"msg {i}"}]}]},
                )
            )
            self.assertEqual(r.status_code, 200)
        self.assertEqual(len(app.state.requests), 3)

        # Validation warnings exposed in /_converse_local/stats (claude-sonnet-4 missing effort)
        stats = asyncio.run(_asgi_req(app, "GET", "/_converse_local/stats")).json()
        self.assertTrue(any("effort" in w for w in stats["validation_warnings"]))

        # Oversized body (> 16 MB) rejected with HTTP 413
        r_big = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse",
                content=b"{}",
                headers={"content-length": str(MAX_REQUEST_BODY_BYTES + 1)},
            )
        )
        self.assertEqual(r_big.status_code, 413)

        # Bounded CacheAuditor LRU
        auditor = CacheAuditor(max_models=2, max_hashes_per_model=2, max_warnings=3)
        for m in ("m1", "m2", "m3"):
            auditor.evaluate(
                m,
                {
                    "system": [{"text": f"2027-01-01T00:00:00 {m}"}, {"cachePoint": {"type": "default"}}],
                    "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                },
            )
        self.assertLessEqual(len(auditor._seen_prefixes), 2)
        self.assertLessEqual(len(auditor.snapshot()["warnings"]), 3)

    def test_is_local_url_and_invalid_upstream_scheme(self) -> None:
        self.assertTrue(_is_local_url("http://127.0.0.1:11434/v1"))
        self.assertTrue(_is_local_url("http://127.0.0.2:11434/v1"))
        self.assertTrue(_is_local_url("http://0.0.0.0:11434/v1"))
        self.assertTrue(_is_local_url("http://[::1]:11434/v1"))
        self.assertTrue(_is_local_url("http://[::ffff:127.0.0.1]:11434/v1"))
        self.assertTrue(_is_local_url("http://localhost:11434/v1"))
        self.assertFalse(_is_local_url("https://api.openai.com/v1"))

        app = create_app(
            ServerConfig(routes=[RouteConfig(mode="bridge", upstream_url="file:///etc/passwd")])
        )
        r = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse",
                {"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
        )
        self.assertEqual(r.status_code, 400)

    def test_config_enum_validation_and_cli_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_cfg = Path(td) / "bad.toml"
            bad_cfg.write_text('error_casing = "SCREAMING"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(bad_cfg)

            rc = cli_main(["serve", "--config", str(bad_cfg)])
            self.assertEqual(rc, 2)

        # CLI --port 0 must be honored (not ignored as falsy)
        with patch("converse_local.cli.uvicorn.run") as mock_run:
            rc_ok = cli_main(["serve", "--port", "0"])
            self.assertEqual(rc_ok, 0)
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args.kwargs["port"], 0)

    def test_mid_stream_latency_applied_once_not_per_frame(self) -> None:
        cfg = ServerConfig(
            routes=[RouteConfig(mode="mock", mock_reply="word " * 30)],
            chaos_rules=[
                ChaosRule(
                    error_type="throttlingException",
                    after_chunks=3,
                    latency_ms=40,
                    remaining_hits=1,
                )
            ],
        )
        app = create_app(cfg)
        with patch("converse_local.server.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            r = asyncio.run(
                _asgi_req(
                    app,
                    "POST",
                    "/model/claude/converse-stream",
                    {"messages": [{"role": "user", "content": [{"text": "go"}]}]},
                )
            )
        self.assertEqual(r.status_code, 200)
        frames = decode_frames(r.content)
        self.assertEqual(frames[-1].message_type, "exception")
        # Exactly 1 sleep of 40ms, NOT 4+ sleeps
        self.assertEqual(mock_sleep.await_count, 1)
        self.assertAlmostEqual(mock_sleep.await_args.args[0], 0.04, places=4)


if __name__ == "__main__":
    unittest.main()
