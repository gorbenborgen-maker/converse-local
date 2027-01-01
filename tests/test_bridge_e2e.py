"""End-to-end tests bridging converse-local to a live local OpenAI-compatible HTTP server."""

from __future__ import annotations

import json
import socket
import threading
import time
import unittest

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from converse_local.config import RouteConfig, ServerConfig
from converse_local.eventstream import decode_frames
from converse_local.pytest_plugin import ConverseLocalServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_fake_openai_app() -> Starlette:
    async def chat_completions(request: Request):
        body = await request.json()
        if body.get("stream"):
            async def _sse():
                chunks = [
                    {"choices": [{"delta": {"content": "Checking "}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_99", "function": {"name": "get_price", "arguments": '{"sku":'}}]}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"A1"}'}}]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 15, "completion_tokens": 7}},
                ]
                for c in chunks:
                    yield f"data: {json.dumps(c)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse(), media_type="text/event-stream")

        return JSONResponse(
            {
                "id": "chatcmpl-local",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_sync_1",
                                    "type": "function",
                                    "function": {"name": "get_price", "arguments": '{"sku":"B2"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 6},
            }
        )

    async def healthz(_req: Request):
        return JSONResponse({"ok": True})

    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        ]
    )


class TestUpstreamBridgeE2E(unittest.TestCase):
    def test_sync_and_stream_bridge_with_tool_calls(self) -> None:
        upstream_port = _free_port()
        uv_cfg = uvicorn.Config(
            _make_fake_openai_app(),
            host="127.0.0.1",
            port=upstream_port,
            ws="none",
            log_level="error",
            access_log=False,
        )
        upstream_srv = uvicorn.Server(uv_cfg)
        t = threading.Thread(target=upstream_srv.run, daemon=True)
        t.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    if httpx.get(f"http://127.0.0.1:{upstream_port}/healthz", timeout=0.2).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(0.02)

            cfg = ServerConfig(
                routes=[
                    RouteConfig(
                        model_pattern="*",
                        mode="bridge",
                        upstream_url=f"http://127.0.0.1:{upstream_port}/v1",
                        upstream_model="qwen3:8b",
                    )
                ]
            )
            with ConverseLocalServer(cfg) as proxy:
                # 1. Sync /converse
                r_sync = httpx.post(
                    f"{proxy.endpoint_url}/model/us.anthropic.claude-sonnet/converse",
                    json={"messages": [{"role": "user", "content": [{"text": "price B2"}]}]},
                    timeout=3.0,
                )
                self.assertEqual(r_sync.status_code, 200)
                data = r_sync.json()
                self.assertEqual(data["stopReason"], "tool_use")
                tu = data["output"]["message"]["content"][0]["toolUse"]
                self.assertEqual(tu["name"], "get_price")
                self.assertEqual(tu["input"], {"sku": "B2"})

                # 2. Stream /converse-stream
                r_stream = httpx.post(
                    f"{proxy.endpoint_url}/model/us.anthropic.claude-sonnet/converse-stream",
                    json={"messages": [{"role": "user", "content": [{"text": "price A1"}]}]},
                    timeout=3.0,
                )
                self.assertEqual(r_stream.status_code, 200)
                frames = decode_frames(r_stream.content)
                tool_inputs = [
                    f.json()["delta"]["toolUse"]["input"]
                    for f in frames
                    if f.event_type == "contentBlockDelta" and "toolUse" in f.json().get("delta", {})
                ]
                self.assertEqual("".join(tool_inputs), '{"sku":"A1"}')
                self.assertEqual(frames[-2].json()["stopReason"], "tool_use")
                self.assertEqual(frames[-1].event_type, "metadata")
        finally:
            upstream_srv.should_exit = True
            t.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
