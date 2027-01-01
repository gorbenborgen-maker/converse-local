"""Tests for VCR cassette record/replay, JSON-pointer miss diffs, and live localhost server."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import httpx

from converse_local.cassette import scrub_headers
from converse_local.config import RouteConfig, ServerConfig
from converse_local.eventstream import decode_frames
from converse_local.pytest_plugin import ConverseLocalServer
from converse_local.server import create_app


async def _asgi_post(app, path: str, json_body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(path, json=json_body)


class TestCassetteAndLiveServer(unittest.TestCase):
    def test_header_scrubbing_removes_sigv4_and_bearer(self) -> None:
        cleaned = scrub_headers(
            {
                "Authorization": "AWS4-HMAC-SHA256 ...",
                "X-Amz-Date": "20270101T000000Z",
                "X-Amz-Security-Token": "topsecret",
                "Content-Type": "application/json",
            }
        )
        self.assertEqual(cleaned, {"Content-Type": "application/json"})

    def test_record_replay_and_miss_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cassette_dir = Path(tmp)
            req = {"messages": [{"role": "user", "content": [{"text": "hello"}]}]}

            # Record
            rec_cfg = ServerConfig(
                cassette_dir=cassette_dir,
                cassette_mode="record",
                routes=[RouteConfig(model_pattern="*", mode="mock", mock_reply="Recorded answer")],
            )
            rec_app = create_app(rec_cfg)
            r1 = asyncio.run(_asgi_post(rec_app, "/model/claude/converse", req))
            self.assertEqual(r1.status_code, 200)

            # Replay exact match (even if mock_reply changed!)
            rep_cfg = ServerConfig(
                cassette_dir=cassette_dir,
                cassette_mode="replay",
                routes=[RouteConfig(model_pattern="*", mode="mock", mock_reply="SHOULD NOT APPEAR")],
            )
            rep_app = create_app(rep_cfg)
            r2 = asyncio.run(_asgi_post(rep_app, "/model/claude/converse", req))
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["output"]["message"]["content"][0]["text"], "Recorded answer")

            # Replay miss returns ResourceNotFoundException with JSON-pointer diff
            drifted_req = {"messages": [{"role": "user", "content": [{"text": "changed prompt"}]}]}
            r3 = asyncio.run(_asgi_post(rep_app, "/model/claude/converse", drifted_req))
            self.assertEqual(r3.status_code, 404)
            self.assertEqual(r3.headers.get("x-amzn-errortype"), "ResourceNotFoundException")
            self.assertIn("/messages/0/content/0/text", r3.json()["message"])

    def test_live_server_context_manager_and_optional_boto3_e2e(self) -> None:
        with ConverseLocalServer() as srv:
            srv.set_mock_response("Live localhost reply")
            resp = httpx.post(
                f"{srv.endpoint_url}/model/us.anthropic.claude-sonnet/converse-stream",
                json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
                timeout=3.0,
            )
            self.assertEqual(resp.status_code, 200)
            frames = decode_frames(resp.content)
            text = "".join(
                f.json()["delta"]["text"] for f in frames if f.event_type == "contentBlockDelta"
            )
            self.assertEqual(text, "Live localhost reply")

            # If boto3 is installed (e.g., CI / user workstation), verify real boto3 client E2E
            try:
                import boto3
                from botocore.exceptions import EventStreamError as BotoEventStreamError
            except ImportError:
                return

            client = boto3.client(
                "bedrock-runtime",
                region_name="us-east-1",
                endpoint_url=srv.endpoint_url,
                aws_access_key_id="test",
                aws_secret_access_key="test",
            )
            try:
                out = client.converse(
                    modelId="us.anthropic.claude-sonnet",
                    messages=[{"role": "user", "content": [{"text": "hello"}]}],
                )
                self.assertEqual(
                    out["output"]["message"]["content"][0]["text"], "Live localhost reply"
                )

                srv.inject_error("throttlingException", after_chunks=1, casing="camel", hits=1)
                stream_resp = client.converse_stream(
                    modelId="us.anthropic.claude-sonnet",
                    messages=[{"role": "user", "content": [{"text": "hello"}]}],
                )
                try:
                    with self.assertRaises(BotoEventStreamError):
                        for _event in stream_resp["stream"]:
                            pass
                finally:
                    stream_resp["stream"].close()
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
