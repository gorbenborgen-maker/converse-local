"""Tests for v0.2.0 features: ApplyGuardrail, inline guardrailConfig, CountTokens, and CacheAuditor."""

from __future__ import annotations

import asyncio
import unittest

import httpx

from converse_local.config import RouteConfig, ServerConfig
from converse_local.eventstream import decode_frames
from converse_local.guardrails import GuardrailPolicy
from converse_local.pytest_plugin import ConverseLocalServer
from converse_local.server import create_app
from converse_local.validator import validate_converse_request


async def _asgi_req(app, method: str, path: str, json_body: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        if method == "GET":
            return await client.get(path)
        return await client.post(path, json=json_body)


class TestV02Features(unittest.TestCase):
    def test_apply_guardrail_blocks_term_and_pii(self) -> None:
        cfg = ServerConfig(
            guardrail_policy=GuardrailPolicy(
                blocked_terms=["forbidden-secret"],
                block_pii=True,
                blocked_message="Blocked by local policy.",
            )
        )
        app = create_app(cfg)

        # Clean input passes
        r_ok = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/guardrail/gr-local/version/1/apply",
                {"source": "INPUT", "content": [{"text": {"text": "Normal engineering question"}}]},
            )
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.json()["action"], "NONE")

        # Blocked term triggers GUARDRAIL_INTERVENED
        r_term = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/guardrail/gr-local/version/1/apply",
                {"source": "INPUT", "content": [{"text": {"text": "Leak forbidden-secret now"}}]},
            )
        )
        self.assertEqual(r_term.status_code, 200)
        body = r_term.json()
        self.assertEqual(body["action"], "GUARDRAIL_INTERVENED")
        self.assertEqual(body["outputs"][0]["text"], "Blocked by local policy.")

        # AWS access key PII triggers GUARDRAIL_INTERVENED
        r_pii = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/guardrail/gr-local/version/1/apply",
                {"source": "OUTPUT", "content": [{"text": {"text": "Key is AKIA1234567890ABCDEF"}}]},
            )
        )
        self.assertEqual(r_pii.status_code, 200)
        self.assertEqual(r_pii.json()["action"], "GUARDRAIL_INTERVENED")

    def test_inline_guardrail_config_intervenes_sync_and_stream_and_respects_guard_content(self) -> None:
        cfg = ServerConfig(
            guardrail_policy=GuardrailPolicy(
                blocked_terms=["drop table"],
                blocked_message="Refused by guardrail.",
            )
        )
        app = create_app(cfg)

        # Sync intervention with trace enabled
        payload = {
            "messages": [{"role": "user", "content": [{"text": "Please run DROP TABLE users"}]}],
            "guardrailConfig": {
                "guardrailIdentifier": "gr-1",
                "guardrailVersion": "1",
                "trace": "enabled",
            },
        }
        r_sync = asyncio.run(_asgi_req(app, "POST", "/model/claude/converse", payload))
        self.assertEqual(r_sync.status_code, 200)
        data = r_sync.json()
        self.assertEqual(data["stopReason"], "guardrail_intervened")
        self.assertEqual(data["output"]["message"]["content"][0]["text"], "Refused by guardrail.")
        self.assertIn("guardrail", data["trace"])

        # Stream intervention emits guardrail_intervened in messageStop
        r_stream = asyncio.run(_asgi_req(app, "POST", "/model/claude/converse-stream", payload))
        self.assertEqual(r_stream.status_code, 200)
        frames = decode_frames(r_stream.content)
        self.assertEqual(frames[-2].event_type, "messageStop")
        self.assertEqual(frames[-2].json()["stopReason"], "guardrail_intervened")

        # Selective guardContent: blocked term in unguarded history is ignored when guardContent is clean
        selective_payload = {
            "messages": [
                {"role": "user", "content": [{"text": "Old history had drop table"}]},
                {"role": "assistant", "content": [{"text": "Understood."}]},
                {
                    "role": "user",
                    "content": [{"guardContent": {"text": {"text": "Safe current question"}}}],
                },
            ],
            "guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"},
        }
        r_sel = asyncio.run(_asgi_req(app, "POST", "/model/claude/converse", selective_payload))
        self.assertEqual(r_sel.status_code, 200)
        self.assertEqual(r_sel.json()["stopReason"], "end_turn")

    def test_count_tokens_endpoint(self) -> None:
        app = create_app(ServerConfig())
        r = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/us.anthropic.claude-sonnet-4/count-tokens",
                {
                    "input": {
                        "converse": {
                            "system": [{"text": "You are a concise engineer."}],
                            "messages": [{"role": "user", "content": [{"text": "Count these tokens please."}]}],
                        }
                    }
                },
            )
        )
        self.assertEqual(r.status_code, 200)
        self.assertGreater(r.json()["inputTokens"], 5)

    def test_multiturn_cache_auditor_hits_and_detects_prefix_drift(self) -> None:
        app = create_app(
            ServerConfig(routes=[RouteConfig(model_pattern="*", mode="mock", mock_reply="ok")])
        )
        stable_system = [{"text": "A" * 5000}, {"cachePoint": {"type": "default"}}]

        # Turn 1: cold write
        r1 = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse",
                {"system": stable_system, "messages": [{"role": "user", "content": [{"text": "turn 1"}]}]},
            )
        )
        u1 = r1.json()["usage"]
        self.assertEqual(u1["cacheReadInputTokens"], 0)
        self.assertGreater(u1["cacheWriteInputTokens"], 0)

        # Turn 2: exact same prefix -> cache hit!
        r2 = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse",
                {"system": stable_system, "messages": [{"role": "user", "content": [{"text": "turn 2"}]}]},
            )
        )
        u2 = r2.json()["usage"]
        self.assertGreater(u2["cacheReadInputTokens"], 0)
        self.assertEqual(u2["cacheWriteInputTokens"], 0)

        # Turn 3: dynamic timestamp injected before cachePoint -> prefix drift + warning
        drifted_system = [
            {"text": "Now=2027-01-01T12:00:00 " + "A" * 5000},
            {"cachePoint": {"type": "default"}},
        ]
        r3 = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/claude/converse",
                {"system": drifted_system, "messages": [{"role": "user", "content": [{"text": "turn 3"}]}]},
            )
        )
        u3 = r3.json()["usage"]
        self.assertEqual(u3["cacheReadInputTokens"], 0)
        self.assertGreater(u3["cacheWriteInputTokens"], 0)

        stats = asyncio.run(_asgi_req(app, "GET", "/_converse_local/stats")).json()
        self.assertEqual(stats["cache"]["hits"], 1)
        self.assertEqual(stats["cache"]["misses"], 2)
        self.assertTrue(any("iso_timestamp" in w for w in stats["cache"]["warnings"]))
        self.assertTrue(any("Prefix drift" in w for w in stats["cache"]["warnings"]))

    def test_unscoped_multiturn_guardrail_warning_in_validator(self) -> None:
        res = validate_converse_request(
            "claude",
            {
                "messages": [
                    {"role": "user", "content": [{"text": "1"}]},
                    {"role": "assistant", "content": [{"text": "2"}]},
                    {"role": "user", "content": [{"text": "3"}]},
                ],
                "guardrailConfig": {"guardrailIdentifier": "g1", "guardrailVersion": "1"},
            },
        )
        self.assertTrue(any("guardContent" in w for w in res.warnings))

    def test_server_handle_guardrail_and_cache_stats_helpers(self) -> None:
        with ConverseLocalServer() as srv:
            srv.set_guardrail_policy(blocked_terms=["banned"])
            resp = httpx.post(
                f"{srv.endpoint_url}/guardrail/g1/version/1/apply",
                json={"source": "INPUT", "content": [{"text": {"text": "this is banned"}}]},
                timeout=3.0,
            )
            self.assertEqual(resp.json()["action"], "GUARDRAIL_INTERVENED")
            self.assertEqual(srv.cache_stats()["hits"], 0)


if __name__ == "__main__":
    unittest.main()


class TestV02VerifierRegressions(unittest.TestCase):
    def test_apply_guardrail_accepts_arn_with_slash(self) -> None:
        from urllib.parse import quote

        cfg = ServerConfig(
            guardrail_policy=GuardrailPolicy(blocked_terms=["forbidden"]),
        )
        app = create_app(cfg)
        arn = "arn:aws:bedrock:us-east-1:123456789012:guardrail/abc123def456"

        # Both percent-encoded and raw ARN paths must succeed (200)
        for path_id in (quote(arn, safe=""), arn):
            resp = asyncio.run(
                _asgi_req(
                    app,
                    "POST",
                    f"/guardrail/{path_id}/version/1/apply",
                    {"source": "INPUT", "content": [{"text": {"text": "contains forbidden word"}}]},
                )
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["action"], "GUARDRAIL_INTERVENED")
            # Finding #6: only wordPolicy should be present (no empty sensitiveInformationPolicy)
            self.assertEqual(len(body["assessments"]), 1)
            self.assertIn("wordPolicy", body["assessments"][0])
            self.assertNotIn("sensitiveInformationPolicy", body["assessments"][0])

    def test_guardrail_trace_enabled_full_and_non_text_guard_content(self) -> None:
        cfg = ServerConfig(
            routes=[RouteConfig(mode="mock", mock_reply="Safe answer")],
            guardrail_policy=GuardrailPolicy(blocked_terms=["secret"]),
        )
        app = create_app(cfg)

        # Finding #4: trace="enabled_full" must emit trace.guardrail
        r1 = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-3-5-sonnet/converse",
                {
                    "guardrailConfig": {
                        "guardrailIdentifier": "g1",
                        "guardrailVersion": "1",
                        "trace": "enabled_full",
                    },
                    "messages": [{"role": "user", "content": [{"text": "tell me the secret"}]}],
                },
            )
        )
        self.assertEqual(r1.status_code, 200)
        b1 = r1.json()
        self.assertEqual(b1["stopReason"], "guardrail_intervened")
        self.assertIn("trace", b1)
        self.assertIn("guardrail", b1["trace"])

        # Finding #5: non-text guardContent must NOT fall back to older user text
        r2 = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-3-5-sonnet/converse",
                {
                    "guardrailConfig": {"guardrailIdentifier": "g1", "guardrailVersion": "1"},
                    "messages": [
                        {"role": "user", "content": [{"text": "older secret text"}]},
                        {"role": "assistant", "content": [{"text": "ok"}]},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "guardContent": {
                                        "image": {"format": "png", "source": {"bytes": "AA=="}}
                                    }
                                }
                            ],
                        },
                    ],
                },
            )
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["stopReason"], "end_turn")

    def test_empty_prefix_before_cache_point_returns_zero_tokens(self) -> None:
        from converse_local.cache_audit import CacheAuditor

        auditor = CacheAuditor()
        payload = {
            "system": [{"cachePoint": {"type": "default"}}, {"text": "after cache point"}],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        out1 = auditor.evaluate("claude-3-5", payload)
        out2 = auditor.evaluate("claude-3-5", payload)
        self.assertEqual(out1.cache_write_tokens, 0)
        self.assertEqual(out2.cache_read_tokens, 0)
        self.assertEqual(auditor.snapshot()["hits"], 0)
        self.assertEqual(auditor.snapshot()["misses"], 0)

    def test_stream_cassette_replay_does_not_mutate_cache_stats(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            cassette_dir = Path(td)
            payload = {
                "system": [{"text": "A" * 500}, {"cachePoint": {"type": "default"}}],
                "messages": [{"role": "user", "content": [{"text": "hello"}]}],
            }
            # Record once
            rec_app = create_app(
                ServerConfig(
                    routes=[RouteConfig(mode="mock", mock_reply="Recorded reply")],
                    cassette_dir=cassette_dir,
                    cassette_mode="record",
                )
            )
            r_rec = asyncio.run(
                _asgi_req(rec_app, "POST", "/model/claude-3-5/converse-stream", payload)
            )
            self.assertEqual(r_rec.status_code, 200)

            # Replay: must not mutate CacheAuditor stats (matches sync handle_converse)
            rep_app = create_app(
                ServerConfig(
                    cassette_dir=cassette_dir,
                    cassette_mode="replay",
                )
            )
            r_rep = asyncio.run(
                _asgi_req(rep_app, "POST", "/model/claude-3-5/converse-stream", payload)
            )
            self.assertEqual(r_rep.status_code, 200)
            stats = asyncio.run(_asgi_req(rep_app, "GET", "/_converse_local/stats")).json()["cache"]
            self.assertEqual(stats["hits"], 0)
            self.assertEqual(stats["misses"], 0)

    def test_count_tokens_empty_invoke_body_returns_zero(self) -> None:
        app = create_app(ServerConfig())
        resp = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-3-5-sonnet/count-tokens",
                {"input": {"invokeModel": {"body": ""}}},
            )
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["inputTokens"], 0)
