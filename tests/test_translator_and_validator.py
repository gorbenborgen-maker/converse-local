"""Tests for Bedrock <-> OpenAI translator and --strict-aws validator."""

from __future__ import annotations

import asyncio
import unittest

from converse_local.translator import (
    bedrock_to_openai_request,
    iter_openai_sse_to_bedrock_events,
    openai_to_bedrock_response,
)
from converse_local.validator import BedrockValidationError, validate_converse_request


class TestTranslator(unittest.TestCase):
    def test_bedrock_to_openai_splits_multi_tool_results_and_maps_tool_choice(self) -> None:
        payload = {
            "system": [{"text": "You are terse."}, {"cachePoint": {"type": "default"}}],
            "messages": [
                {"role": "user", "content": [{"text": "Check weather and time."}]},
                {
                    "role": "assistant",
                    "content": [
                        {"toolUse": {"toolUseId": "t1", "name": "weather", "input": {"city": "NYC"}}},
                        {"toolUse": {"toolUseId": "t2", "name": "clock", "input": {}}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"toolResult": {"toolUseId": "t1", "content": [{"json": {"temp_c": 18}}]}},
                        {"toolResult": {"toolUseId": "t2", "content": [{"text": "12:00 UTC"}]}},
                        {"text": "Summarize both."},
                    ],
                },
            ],
            "inferenceConfig": {"maxTokens": 256, "temperature": 0.2},
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": "weather",
                            "description": "Get weather",
                            "inputSchema": {"json": {"type": "object", "properties": {}}},
                        }
                    }
                ],
                "toolChoice": {"any": {}},
            },
        }
        oai = bedrock_to_openai_request(payload, upstream_model="qwen3:8b", stream=False)
        self.assertEqual(oai["model"], "qwen3:8b")
        self.assertEqual(oai["max_tokens"], 256)
        self.assertEqual(oai["tool_choice"], "required")
        roles = [m["role"] for m in oai["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "tool", "user"])
        self.assertEqual(oai["messages"][3]["tool_call_id"], "t1")
        self.assertEqual(oai["messages"][3]["content"], '{"temp_c":18}')
        self.assertEqual(oai["messages"][4]["tool_call_id"], "t2")
        self.assertEqual(oai["messages"][5]["content"], "Summarize both.")

    def test_openai_empty_tool_arguments_normalized_to_empty_dict(self) -> None:
        oai_resp = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "ping", "arguments": ""}}
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
        res = openai_to_bedrock_response(oai_resp, cache_points=1)
        self.assertEqual(res["stopReason"], "tool_use")
        self.assertEqual(res["output"]["message"]["content"][0]["toolUse"]["input"], {})
        self.assertEqual(res["usage"]["cacheWriteInputTokens"], 10)

    def test_sse_stream_text_and_parallel_tool_calls_sequential_indices(self) -> None:
        sse_chunks = [
            'data: {"choices":[{"delta":{"content":"Working..."}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"{\\"id\\":"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"42}"}}]}}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":9}}',
            "data: [DONE]",
        ]

        async def _gen():
            for line in sse_chunks:
                yield line

        async def _collect():
            return [ev async for ev in iter_openai_sse_to_bedrock_events(_gen())]

        events = asyncio.run(_collect())
        types = [t for t, _ in events]
        self.assertEqual(types[0], "messageStart")
        self.assertEqual(types[-2], "messageStop")
        self.assertEqual(types[-1], "metadata")

        # Verify text block index 0 closes before tool block index 1 opens
        starts = [p["contentBlockIndex"] for t, p in events if t == "contentBlockStart"]
        self.assertEqual(starts, [1])  # Only toolUse emits contentBlockStart (Smithy tagged union)
        tool_deltas = [
            p["delta"]["toolUse"]["input"]
            for t, p in events
            if t == "contentBlockDelta" and "toolUse" in p["delta"]
        ]
        self.assertEqual("".join(tool_deltas), '{"id":42}')


class TestStrictValidator(unittest.TestCase):
    def test_nova_rejects_cache_point_in_tools_strict(self) -> None:
        payload = {
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
            "toolConfig": {
                "tools": [
                    {"toolSpec": {"name": "get_time", "inputSchema": {"json": {"type": "object"}}}},
                    {"cachePoint": {"type": "default"}},
                ]
            },
        }
        with self.assertRaises(BedrockValidationError) as ctx:
            validate_converse_request("amazon.nova-pro-v1:0", payload, strict=True)
        self.assertIn("Nova", str(ctx.exception))

    def test_claude_cache_point_below_threshold_strict(self) -> None:
        payload = {
            "system": [{"text": "short prompt"}, {"cachePoint": {"type": "default"}}],
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
        }
        with self.assertRaises(BedrockValidationError) as ctx:
            validate_converse_request("us.anthropic.claude-sonnet-4-20250514-v1:0", payload, strict=True)
        self.assertIn("1024", str(ctx.exception))

    def test_unpaired_tool_result_rejected_in_strict_mode(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [{"toolResult": {"toolUseId": "missing_id", "content": [{"text": "ok"}]}}],
                }
            ]
        }
        with self.assertRaises(BedrockValidationError):
            validate_converse_request("anthropic.claude-3-5-sonnet", payload, strict=True)


if __name__ == "__main__":
    unittest.main()
