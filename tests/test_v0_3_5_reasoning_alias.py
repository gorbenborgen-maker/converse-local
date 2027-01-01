"""Tests for v0.3.5 Ollama `reasoning` alias support and quickstart reasoning-block handling."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from converse_local.translator import (
    iter_openai_sse_to_bedrock_events,
    openai_to_bedrock_response,
)


async def _aiter(lines: list[str]):
    for line in lines:
        yield line


class TestV035ReasoningAlias(unittest.TestCase):
    def test_sync_ollama_reasoning_alias_emits_reasoning_content(self) -> None:
        openai_resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning": "Let me think briefly.",
                        "content": "Hello!",
                    },
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10},
        }
        resp = openai_to_bedrock_response(openai_resp)
        blocks = resp["output"]["message"]["content"]
        self.assertEqual(len(blocks), 2)
        self.assertEqual(
            blocks[0]["reasoningContent"]["reasoningText"]["text"],
            "Let me think briefly.",
        )
        self.assertTrue(blocks[0]["reasoningContent"]["reasoningText"]["signature"])
        self.assertEqual(blocks[1], {"text": "Hello!"})

    def test_sync_reasoning_content_takes_precedence_over_reasoning_alias(self) -> None:
        openai_resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Primary reasoning.",
                        "reasoning": "Secondary alias.",
                        "content": "Answer.",
                    },
                }
            ],
        }
        resp = openai_to_bedrock_response(openai_resp)
        blocks = resp["output"]["message"]["content"]
        self.assertEqual(
            blocks[0]["reasoningContent"]["reasoningText"]["text"],
            "Primary reasoning.",
        )
        self.assertEqual(blocks[1], {"text": "Answer."})

    def test_sync_non_string_reasoning_ignored_safely(self) -> None:
        openai_resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning": {"effort": "high"},
                        "content": "Clean text.",
                    },
                }
            ],
        }
        resp = openai_to_bedrock_response(openai_resp)
        self.assertEqual(resp["output"]["message"]["content"], [{"text": "Clean text."}])

    def test_stream_ollama_reasoning_alias_emits_reasoning_and_text_deltas(self) -> None:
        chunks = [
            {
                "choices": [
                    {
                        "delta": {"role": "assistant", "reasoning": "Step 1. "},
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [
                    {"delta": {"reasoning": "Step 2."}, "finish_reason": None}
                ]
            },
            {
                "choices": [
                    {"delta": {"content": "Final answer."}, "finish_reason": "stop"}
                ]
            },
        ]
        sse = [f"data: {json.dumps(c)}\n" for c in chunks] + ["data: [DONE]\n"]

        async def _collect():
            return [ev async for ev in iter_openai_sse_to_bedrock_events(_aiter(sse))]

        events = asyncio.run(_collect())
        r_texts = [
            ev[1]["delta"]["reasoningContent"]["text"]
            for ev in events
            if ev[0] == "contentBlockDelta"
            and "reasoningContent" in ev[1]["delta"]
            and "text" in ev[1]["delta"]["reasoningContent"]
        ]
        r_sigs = [
            ev[1]["delta"]["reasoningContent"]["signature"]
            for ev in events
            if ev[0] == "contentBlockDelta"
            and "reasoningContent" in ev[1]["delta"]
            and "signature" in ev[1]["delta"]["reasoningContent"]
        ]
        t_texts = [
            ev[1]["delta"]["text"]
            for ev in events
            if ev[0] == "contentBlockDelta" and "text" in ev[1]["delta"]
        ]
        self.assertEqual("".join(r_texts), "Step 1. Step 2.")
        self.assertEqual(len(r_sigs), 1)
        self.assertTrue(r_sigs[0])
        self.assertEqual("".join(t_texts), "Final answer.")

    def test_stream_non_string_reasoning_ignored_safely(self) -> None:
        chunks = [
            {
                "choices": [
                    {
                        "delta": {"reasoning": {"bad": True}, "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ]
            }
        ]
        sse = [f"data: {json.dumps(c)}\n" for c in chunks] + ["data: [DONE]\n"]

        async def _collect():
            return [ev async for ev in iter_openai_sse_to_bedrock_events(_aiter(sse))]

        events = asyncio.run(_collect())
        self.assertFalse(
            any(
                ev[0] == "contentBlockDelta" and "reasoningContent" in ev[1]["delta"]
                for ev in events
            )
        )
        t_texts = [
            ev[1]["delta"]["text"]
            for ev in events
            if ev[0] == "contentBlockDelta" and "text" in ev[1]["delta"]
        ]
        self.assertEqual("".join(t_texts), "Hi")

    def test_boto3_quickstart_handles_reasoning_block_first(self) -> None:
        quickstart_path = Path(__file__).resolve().parents[1] / "examples" / "boto3_quickstart.py"
        fake_boto3 = MagicMock()
        fake_client = MagicMock()
        fake_boto3.client.return_value = fake_client
        fake_client.converse.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "reasoningContent": {
                                "reasoningText": {"text": "Thinking...", "signature": "sig"}
                            }
                        },
                        {"text": "Hello!"},
                    ],
                }
            }
        }
        buf = io.StringIO()
        with (
            patch.dict(sys.modules, {"boto3": fake_boto3}),
            patch.dict(os.environ, {}, clear=False),
            redirect_stdout(buf),
        ):
            spec = importlib.util.spec_from_file_location("boto3_quickstart_test", quickstart_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.main()

        out = buf.getvalue()
        self.assertIn("[thinking] Thinking...", out)
        self.assertIn("Hello!", out)
        fake_client.close.assert_called_once()

    def test_sync_whitespace_only_reasoning_falls_back_to_think_tags(self) -> None:
        openai_resp = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "   ",
                        "reasoning": "  ",
                        "content": "<think>real thought</think>Hello!",
                    },
                }
            ],
        }
        resp = openai_to_bedrock_response(openai_resp)
        blocks = resp["output"]["message"]["content"]
        self.assertEqual(blocks[0]["reasoningContent"]["reasoningText"]["text"], "real thought")
        self.assertEqual(blocks[1], {"text": "Hello!"})


if __name__ == "__main__":
    unittest.main()
