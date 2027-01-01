"""Tests for ASGI server, ARN routing, streaming, mid-stream chaos, and upstream bridge."""

from __future__ import annotations

import asyncio
import unittest
from urllib.parse import quote

import httpx

from converse_local.chaos import parse_inject_spec
from converse_local.config import RouteConfig, ServerConfig
from converse_local.eventstream import CONTENT_TYPE_EVENTSTREAM, decode_frames
from converse_local.server import create_app


async def _asgi_post(app, path: str, json_body: dict, headers: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(path, json=json_body, headers=headers or {})


class TestServerAndChaos(unittest.TestCase):
    def test_arn_model_id_with_slashes_routes_cleanly(self) -> None:
        arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/my-profile"
        cfg = ServerConfig(
            routes=[RouteConfig(model_pattern="*application-inference-profile/*", mode="mock", mock_reply="ARN OK")]
        )
        app = create_app(cfg)
        encoded_arn = quote(arn, safe="")
        resp = asyncio.run(
            _asgi_post(
                app,
                f"/model/{encoded_arn}/converse",
                {"messages": [{"role": "user", "content": [{"text": "ping"}]}]},
                headers={"Authorization": "AWS4-HMAC-SHA256 Credential=SECRET"},
            )
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["output"]["message"]["content"][0]["text"], "ARN OK")
        # Verify SigV4 Authorization header was scrubbed from captured requests
        self.assertNotIn("authorization", {k.lower() for k in app.state.requests[0]["headers"]})

    def test_converse_stream_normal_and_midstream_camel_throttling_with_retry_recovery(self) -> None:
        rule = parse_inject_spec("throttlingException:after=2:hits=1", default_casing="camel")
        cfg = ServerConfig(
            routes=[
                RouteConfig(
                    model_pattern="*",
                    mode="mock",
                    mock_reply="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                )
            ],
            chaos_rules=[rule],
        )
        app = create_app(cfg)
        body = {"messages": [{"role": "user", "content": [{"text": "stream please"}]}]}

        # Attempt 1: fails mid-stream after 2 delta chunks with camelCase throttlingException
        resp1 = asyncio.run(_asgi_post(app, "/model/us.anthropic.claude-sonnet/converse-stream", body))
        self.assertEqual(resp1.status_code, 200)
        self.assertIn(CONTENT_TYPE_EVENTSTREAM, resp1.headers["content-type"])
        frames1 = decode_frames(resp1.content)
        deltas1 = [f for f in frames1 if f.event_type == "contentBlockDelta"]
        self.assertEqual(len(deltas1), 2)
        self.assertEqual(frames1[-1].message_type, "exception")
        self.assertEqual(frames1[-1].exception_type, "throttlingException")

        # Attempt 2 (retry): hits=1 expired, so full stream completes cleanly with metadata
        resp2 = asyncio.run(_asgi_post(app, "/model/us.anthropic.claude-sonnet/converse-stream", body))
        frames2 = decode_frames(resp2.content)
        self.assertEqual(frames2[0].event_type, "messageStart")
        self.assertEqual(frames2[-2].event_type, "messageStop")
        self.assertEqual(frames2[-1].event_type, "metadata")
        full_text = "".join(
            f.json()["delta"]["text"] for f in frames2 if f.event_type == "contentBlockDelta"
        )
        self.assertEqual(full_text, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

    def test_pre_response_http429_sets_x_amzn_errortype_header(self) -> None:
        cfg = ServerConfig(chaos_rules=[parse_inject_spec("http429")])
        app = create_app(cfg)
        resp = asyncio.run(
            _asgi_post(
                app,
                "/model/anthropic.claude/converse",
                {"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
        )
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.headers.get("x-amzn-errortype"), "ThrottlingException")


if __name__ == "__main__":
    unittest.main()
