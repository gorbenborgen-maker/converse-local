"""Tests for v0.3.0 features: Structured Outputs + strict tools, Extended Thinking, Mid-Stream Output Guardrails."""

from __future__ import annotations

import asyncio
import json
import unittest

import httpx

from converse_local.config import RouteConfig, ServerConfig
from converse_local.eventstream import decode_frames
from converse_local.guardrails import GuardrailPolicy
from converse_local.server import create_app
from converse_local.translator import (
    bedrock_to_openai_request,
    iter_openai_sse_to_bedrock_events,
    openai_to_bedrock_response,
)
from converse_local.validator import BedrockValidationError, validate_converse_request


async def _asgi_req(app, method: str, path: str, json_body: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        if method == "GET":
            return await client.get(path)
        return await client.post(path, json=json_body)


class TestV03StructuredOutputsAndStrictTools(unittest.TestCase):
    def test_strict_validator_rejects_missing_additional_properties_and_unsupported_keywords(self) -> None:
        bad_schema = {
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {"x": {"type": "string"}},
                    # missing additionalProperties: false
                }
            },
            "additionalProperties": False,
        }
        payload = {
            "outputConfig": {
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "name": "order_summary",
                            "schema": json.dumps(bad_schema),
                        }
                    },
                }
            },
            "messages": [{"role": "user", "content": [{"text": "summarize"}]}],
        }
        # Non-strict emits warning
        res = validate_converse_request("anthropic.claude-sonnet-4-5", payload, strict=False)
        self.assertTrue(any("additionalProperties" in w for w in res.warnings))
        # Strict raises BedrockValidationError
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("anthropic.claude-sonnet-4-5", payload, strict=True)

        # Strict toolSpec with unsupported keyword (`patternProperties`)
        bad_tool_payload = {
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": "lookup",
                            "strict": True,
                            "inputSchema": {
                                "json": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "patternProperties": {"^x-": {"type": "string"}},
                                }
                            },
                        }
                    }
                ]
            },
            "messages": [{"role": "user", "content": [{"text": "call lookup"}]}],
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("anthropic.claude-sonnet-4-5", bad_tool_payload, strict=True)

    def test_translator_maps_output_config_and_strict_tool_to_openai(self) -> None:
        valid_schema = {
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
            "additionalProperties": False,
        }
        payload = {
            "outputConfig": {
                "effort": "low",
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "name": "status_reply",
                            "schema": json.dumps(valid_schema),
                        }
                    },
                },
            },
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": "get_weather",
                            "description": "Weather lookup",
                            "strict": True,
                            "inputSchema": {"json": valid_schema},
                        }
                    }
                ]
            },
            "messages": [{"role": "user", "content": [{"text": "check status"}]}],
        }
        # Strict validation passes cleanly
        validate_converse_request("anthropic.claude-sonnet-5", payload, strict=True)

        oai = bedrock_to_openai_request(payload, upstream_model="qwen3:14b", stream=False)
        self.assertEqual(oai["reasoning_effort"], "low")
        self.assertEqual(oai["response_format"]["type"], "json_schema")
        self.assertEqual(oai["response_format"]["json_schema"]["name"], "status_reply")
        self.assertEqual(oai["response_format"]["json_schema"]["schema"], valid_schema)
        self.assertTrue(oai["response_format"]["json_schema"]["strict"])
        self.assertTrue(oai["tools"][0]["function"]["strict"])

    def test_invalid_effort_rejected_and_missing_effort_warns_on_reasoning_model(self) -> None:
        payload_no_effort = {
            "messages": [{"role": "user", "content": [{"text": "think about this"}]}]
        }
        res = validate_converse_request("us.zai.glm-5.4", payload_no_effort, strict=False)
        self.assertTrue(any("outputConfig.effort" in w for w in res.warnings))

        payload_bad_effort = {
            "outputConfig": {"effort": "ultra"},
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("us.zai.glm-5.4", payload_bad_effort, strict=False)


class TestV03ExtendedThinking(unittest.TestCase):
    def test_sync_and_stream_openai_reasoning_to_bedrock_reasoning_content(self) -> None:
        # 1. Sync: reasoning_content field
        resp1 = openai_to_bedrock_response(
            {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Step 1: check inputs.",
                            "content": "Final answer.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            }
        )
        blocks = resp1["output"]["message"]["content"]
        self.assertEqual(len(blocks), 2)
        self.assertIn("reasoningContent", blocks[0])
        rt = blocks[0]["reasoningContent"]["reasoningText"]
        self.assertEqual(rt["text"], "Step 1: check inputs.")
        self.assertTrue(rt["signature"].startswith("converse_local_sig_"))
        self.assertEqual(blocks[1], {"text": "Final answer."})

        # 2. Sync: inline <think>...</think> extraction
        resp2 = openai_to_bedrock_response(
            {
                "choices": [
                    {
                        "message": {"content": "<think>Hidden chain</think>\nVisible reply"},
                        "finish_reason": "stop",
                    }
                ]
            }
        )
        b2 = resp2["output"]["message"]["content"]
        self.assertEqual(b2[0]["reasoningContent"]["reasoningText"]["text"], "Hidden chain")
        self.assertEqual(b2[1]["text"], "Visible reply")

        # 3. Stream: reasoning_content deltas -> signature delta -> text deltas
        async def _fake_sse():
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "Think "}}]},
                {"choices": [{"delta": {"reasoning_content": "hard."}}]},
                {"choices": [{"delta": {"content": "Answer!"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
            for c in chunks:
                yield f"data: {json.dumps(c)}"
            yield "data: [DONE]"

        async def _collect():
            return [ev async for ev in iter_openai_sse_to_bedrock_events(_fake_sse())]

        events = asyncio.run(_collect())
        deltas = [p["delta"] for t, p in events if t == "contentBlockDelta"]
        self.assertEqual(deltas[0], {"reasoningContent": {"text": "Think "}})
        self.assertEqual(deltas[1], {"reasoningContent": {"text": "hard."}})
        self.assertIn("signature", deltas[2]["reasoningContent"])
        self.assertEqual(deltas[3], {"text": "Answer!"})

    def test_strict_validator_catches_missing_reasoning_signature_on_multiturn_replay(self) -> None:
        payload = {
            "messages": [
                {"role": "user", "content": [{"text": "run tool"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "I should call tool"}}},
                        {"toolUse": {"toolUseId": "tu_1", "name": "ping", "input": {}}},
                    ],
                },
                {
                    "role": "user",
                    "content": [{"toolResult": {"toolUseId": "tu_1", "content": [{"text": "pong"}]}}],
                },
            ]
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("anthropic.claude-sonnet-4-5", payload, strict=True)

        # Adding signature passes strict validation
        payload["messages"][1]["content"][0]["reasoningContent"]["reasoningText"]["signature"] = (
            "sig_valid_123"
        )
        validate_converse_request("anthropic.claude-sonnet-4-5", payload, strict=True)

    def test_mock_reasoning_and_redacted_reasoning_sync_and_stream(self) -> None:
        # Mock reasoningText
        app1 = create_app(
            ServerConfig(
                routes=[
                    RouteConfig(
                        mode="mock",
                        mock_reasoning="Inspecting logs first.",
                        mock_reply="All clear.",
                    )
                ]
            )
        )
        r_sync = asyncio.run(
            _asgi_req(
                app1,
                "POST",
                "/model/claude-sonnet-5/converse",
                {"messages": [{"role": "user", "content": [{"text": "status?"}]}]},
            )
        )
        self.assertEqual(r_sync.status_code, 200)
        content = r_sync.json()["output"]["message"]["content"]
        self.assertIn("reasoningContent", content[0])
        self.assertEqual(content[1]["text"], "All clear.")

        # Mock redactedContent in stream
        app2 = create_app(
            ServerConfig(
                routes=[
                    RouteConfig(
                        mode="mock",
                        mock_redacted_reasoning=True,
                        mock_reply="Done.",
                    )
                ]
            )
        )
        r_stream = asyncio.run(
            _asgi_req(
                app2,
                "POST",
                "/model/claude-sonnet-5/converse-stream",
                {"messages": [{"role": "user", "content": [{"text": "status?"}]}]},
            )
        )
        self.assertEqual(r_stream.status_code, 200)
        frames = decode_frames(r_stream.content)
        deltas = [f.json()["delta"] for f in frames if f.event_type == "contentBlockDelta"]
        self.assertIn("redactedContent", deltas[0]["reasoningContent"])
        self.assertEqual(deltas[1], {"text": "Done."})


class TestV03MidStreamOutputGuardrails(unittest.TestCase):
    def test_sync_converse_output_guardrail_intervenes_with_output_assessments(self) -> None:
        app = create_app(
            ServerConfig(
                routes=[
                    RouteConfig(
                        mode="mock",
                        mock_reply="Here is the leaked key: AKIAIOSFODNN7EXAMPLE",
                    )
                ],
                guardrail_policy=GuardrailPolicy(
                    block_pii=True,
                    blocked_message="Output blocked by local guardrail.",
                ),
            )
        )
        resp = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-sonnet-4-5/converse",
                {
                    "guardrailConfig": {
                        "guardrailIdentifier": "gr-out",
                        "guardrailVersion": "1",
                        "trace": "enabled",
                    },
                    "messages": [{"role": "user", "content": [{"text": "show config"}]}],
                },
            )
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["stopReason"], "guardrail_intervened")
        self.assertEqual(
            body["output"]["message"]["content"],
            [{"text": "Output blocked by local guardrail."}],
        )
        self.assertIn("outputAssessments", body["trace"]["guardrail"])

    def test_stream_output_guardrail_sync_mode_suppresses_unsafe_deltas(self) -> None:
        app = create_app(
            ServerConfig(
                routes=[
                    RouteConfig(
                        mode="mock",
                        mock_reply="Safe prefix then TOPSECRET token at the end.",
                    )
                ],
                guardrail_policy=GuardrailPolicy(
                    blocked_terms=["TOPSECRET"],
                    blocked_message="Blocked in sync mode.",
                ),
            )
        )
        resp = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-sonnet-4-5/converse-stream",
                {
                    "guardrailConfig": {
                        "guardrailIdentifier": "gr-out",
                        "guardrailVersion": "1",
                        "streamProcessingMode": "sync",
                        "trace": "enabled",
                    },
                    "messages": [{"role": "user", "content": [{"text": "hello"}]}],
                },
            )
        )
        self.assertEqual(resp.status_code, 200)
        frames = decode_frames(resp.content)
        text_deltas = [
            f.json()["delta"]["text"]
            for f in frames
            if f.event_type == "contentBlockDelta" and "text" in f.json().get("delta", {})
        ]
        # In sync mode, the unsafe prefix was buffered and NEVER leaked before intervention
        self.assertEqual(text_deltas, ["Blocked in sync mode."])
        stop_ev = next(f.json() for f in frames if f.event_type == "messageStop")
        self.assertEqual(stop_ev["stopReason"], "guardrail_intervened")
        meta_ev = next(f.json() for f in frames if f.event_type == "metadata")
        self.assertIn("outputAssessments", meta_ev["trace"]["guardrail"])

    def test_stream_output_guardrail_async_mode_emits_prefix_then_intervenes_midstream(self) -> None:
        app = create_app(
            ServerConfig(
                routes=[
                    RouteConfig(
                        mode="mock",
                        mock_reply="Safe prefix chunk then TOPSECRET leaked mid-stream.",
                    )
                ],
                guardrail_policy=GuardrailPolicy(
                    blocked_terms=["TOPSECRET"],
                    blocked_message="Blocked in async mode.",
                ),
            )
        )
        resp = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-sonnet-4-5/converse-stream",
                {
                    "guardrailConfig": {
                        "guardrailIdentifier": "gr-out",
                        "guardrailVersion": "1",
                        "streamProcessingMode": "async",
                        "trace": "enabled_full",
                    },
                    "messages": [{"role": "user", "content": [{"text": "hello"}]}],
                },
            )
        )
        self.assertEqual(resp.status_code, 200)
        frames = decode_frames(resp.content)
        text_deltas = [
            f.json()["delta"]["text"]
            for f in frames
            if f.event_type == "contentBlockDelta" and "text" in f.json().get("delta", {})
        ]
        # In async mode, earlier chunks were forwarded live before intervention terminated the stream
        self.assertGreater(len(text_deltas), 1)
        self.assertEqual(text_deltas[-1], "Blocked in async mode.")
        stop_ev = next(f.json() for f in frames if f.event_type == "messageStop")
        self.assertEqual(stop_ev["stopReason"], "guardrail_intervened")
        meta_ev = next(f.json() for f in frames if f.event_type == "metadata")
        self.assertIn("outputAssessments", meta_ev["trace"]["guardrail"])


class TestV03VerifierRegressions(unittest.TestCase):
    def test_sync_output_guardrail_still_enforces_midstream_chaos_after_chunks(self) -> None:
        from converse_local.config import ChaosRule

        app = create_app(
            ServerConfig(
                routes=[
                    RouteConfig(
                        mode="mock",
                        mock_reply="Chunk one and chunk two and chunk three and chunk four.",
                    )
                ],
                guardrail_policy=GuardrailPolicy(blocked_terms=["NEVER_MATCHES"]),
                chaos_rules=[
                    ChaosRule(
                        error_type="throttlingException",
                        after_chunks=2,
                        remaining_hits=1,
                    )
                ],
            )
        )
        resp = asyncio.run(
            _asgi_req(
                app,
                "POST",
                "/model/anthropic.claude-sonnet-4-5/converse-stream",
                {
                    "guardrailConfig": {
                        "guardrailIdentifier": "gr-1",
                        "guardrailVersion": "1",
                        "streamProcessingMode": "sync",
                    },
                    "messages": [{"role": "user", "content": [{"text": "go"}]}],
                },
            )
        )
        self.assertEqual(resp.status_code, 200)
        frames = decode_frames(resp.content)
        deltas = [f for f in frames if f.event_type == "contentBlockDelta"]
        exceptions = [f for f in frames if f.message_type == "exception"]
        self.assertEqual(len(deltas), 2)
        self.assertEqual(len(exceptions), 1)
        self.assertEqual(exceptions[0].exception_type, "throttlingException")

    def test_stream_inline_think_tags_split_across_chunks_translate_to_reasoning_content(self) -> None:
        async def _fake_sse():
            chunks = [
                {"choices": [{"delta": {"content": "<thi"}}]},
                {"choices": [{"delta": {"content": "nk>step one "}}]},
                {"choices": [{"delta": {"content": "step two</th"}}]},
                {"choices": [{"delta": {"content": "ink>\nfinal answer"}}]},
                {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
            for c in chunks:
                yield f"data: {json.dumps(c)}"
            yield "data: [DONE]"

        async def _collect():
            return [ev async for ev in iter_openai_sse_to_bedrock_events(_fake_sse())]

        events = asyncio.run(_collect())
        deltas = [p["delta"] for t, p in events if t == "contentBlockDelta"]
        r_texts = [
            d["reasoningContent"]["text"]
            for d in deltas
            if "reasoningContent" in d and "text" in d["reasoningContent"]
        ]
        sigs = [
            d["reasoningContent"]["signature"]
            for d in deltas
            if "reasoningContent" in d and "signature" in d["reasoningContent"]
        ]
        texts = [d["text"] for d in deltas if "text" in d]
        self.assertEqual("".join(r_texts), "step one step two")
        self.assertEqual(len(sigs), 1)
        self.assertEqual("".join(texts), "final answer")

    def test_load_config_reads_mock_reasoning_fields_from_toml(self) -> None:
        import tempfile
        from pathlib import Path

        from converse_local.config import load_config

        toml_body = """
[[routes]]
model_pattern = "*sonnet*"
mode = "mock"
mock_reply = "ok"
mock_reasoning = "internal thought"
mock_redacted_reasoning = true
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.toml"
            p.write_text(toml_body, encoding="utf-8")
            cfg = load_config(p)
            self.assertEqual(cfg.routes[0].mock_reasoning, "internal thought")
            self.assertTrue(cfg.routes[0].mock_redacted_reasoning)
