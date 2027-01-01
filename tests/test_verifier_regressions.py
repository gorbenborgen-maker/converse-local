"""Regression tests for every CRITICAL, HIGH, MEDIUM, and LOW finding from Verifier audit."""

from __future__ import annotations

import asyncio
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import httpx

from converse_local.cassette import CassetteStore, json_pointer_diff
from converse_local.chaos import DEFAULT_HTTP_STATUS, parse_inject_spec
from converse_local.config import ChaosRule, RouteConfig, ServerConfig
from converse_local.eventstream import EventStreamError, decode_frames
from converse_local.server import create_app
from converse_local.translator import bedrock_to_openai_request, build_mock_stream_events
from converse_local.validator import BedrockValidationError, validate_converse_request

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


async def _asgi_post(app, path: str, json_body: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(path, json=json_body)


class TestVerifierRegressions(unittest.TestCase):
    def test_pyproject_pep639_metadata_valid(self) -> None:
        pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertIn("hatchling>=1.27", data["build-system"]["requires"])
        classifiers = data["project"].get("classifiers", [])
        self.assertFalse(any(c.startswith("License ::") for c in classifiers))
        self.assertEqual(data["project"]["license"], "Apache-2.0")
        self.assertEqual(data["project"]["license-files"], ["LICENSE", "NOTICE"])

    def test_after_chunks_zero_emits_zero_deltas(self) -> None:
        cfg = ServerConfig(
            routes=[RouteConfig(model_pattern="*", mode="mock", mock_reply="Long enough for deltas")],
            chaos_rules=[ChaosRule(error_type="throttlingException", after_chunks=0, remaining_hits=1)],
        )
        app = create_app(cfg)
        resp = asyncio.run(
            _asgi_post(
                app,
                "/model/claude/converse-stream",
                {"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
        )
        self.assertEqual(resp.status_code, 200)
        frames = decode_frames(resp.content)
        deltas = [f for f in frames if f.event_type == "contentBlockDelta"]
        self.assertEqual(len(deltas), 0)
        self.assertEqual(frames[-1].message_type, "exception")
        self.assertEqual(frames[-1].exception_type, "throttlingException")

    def test_cassette_404_miss_does_not_consume_midstream_chaos_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ServerConfig(
                cassette_dir=Path(tmp),
                cassette_mode="replay",
                chaos_rules=[parse_inject_spec("throttlingException:after=1:hits=1")],
            )
            app = create_app(cfg)
            resp = asyncio.run(
                _asgi_post(
                    app,
                    "/model/claude/converse-stream",
                    {"messages": [{"role": "user", "content": [{"text": "miss"}]}]},
                )
            )
            self.assertEqual(resp.status_code, 404)
            # Chaos rule must remain unconsumed
            self.assertIsNotNone(app.state.chaos.next_mid_stream_error())

    def test_malformed_eventstream_header_bounds_raise_eventstream_error(self) -> None:
        # Valid prelude/message CRCs, but header claims name_len=16 with only 5 bytes available
        bad_headers = b"\x10hello"
        payload = b"{}"
        total_len = 12 + len(bad_headers) + len(payload) + 4
        prelude_no_crc = struct.pack("!II", total_len, len(bad_headers))
        prelude_crc = zlib.crc32(prelude_no_crc) & 0xFFFFFFFF
        body = prelude_no_crc + struct.pack("!I", prelude_crc) + bad_headers + payload
        msg_crc = zlib.crc32(body) & 0xFFFFFFFF
        frame = body + struct.pack("!I", msg_crc)

        with self.assertRaises(EventStreamError):
            decode_frames(frame)

    def test_streaming_bridge_unreachable_upstream_emits_service_unavailable_frame(self) -> None:
        cfg = ServerConfig(
            routes=[
                RouteConfig(
                    model_pattern="*",
                    mode="bridge",
                    upstream_url="http://127.0.0.1:1/v1",
                    upstream_model="qwen3:8b",
                )
            ],
            timeout_seconds=1.0,
        )
        app = create_app(cfg)
        resp = asyncio.run(
            _asgi_post(
                app,
                "/model/claude/converse-stream",
                {"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
            )
        )
        self.assertEqual(resp.status_code, 200)
        frames = decode_frames(resp.content)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].message_type, "exception")
        self.assertEqual(frames[0].exception_type, "serviceUnavailableException")

    def test_tool_result_error_status_preserved_in_openai_translation(self) -> None:
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": "t1",
                                "status": "error",
                                "content": [{"text": "division by zero"}],
                            }
                        }
                    ],
                }
            ]
        }
        oai = bedrock_to_openai_request(payload, upstream_model="qwen3:8b")
        self.assertEqual(oai["messages"][0]["role"], "tool")
        self.assertTrue(oai["messages"][0]["content"].startswith("[TOOL ERROR]"))
        self.assertIn("division by zero", oai["messages"][0]["content"])

    def test_cassette_record_deduplicates_identical_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CassetteStore(Path(tmp))
            req = {"messages": [{"role": "user", "content": [{"text": "dup"}]}]}
            resp = {"output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}}}
            store.record("converse", "claude", req, resp)
            store.record("converse", "claude", req, resp)
            lines = (Path(tmp) / "converse_cassettes.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)

    def test_json_pointer_diff_escapes_rfc6901_chars(self) -> None:
        diffs = json_pointer_diff({"a/b": 1, "c~d": 2}, {"a/b": 9, "c~d": 8})
        self.assertTrue(any(d.startswith("/a~1b:") for d in diffs))
        self.assertTrue(any(d.startswith("/c~0d:") for d in diffs))

    def test_empty_mock_stream_emits_empty_text_block(self) -> None:
        events = build_mock_stream_events("")
        types = [t for t, _ in events]
        self.assertNotIn("contentBlockStart", types)
        self.assertIn("contentBlockDelta", types)
        self.assertIn("contentBlockStop", types)

    def test_system_non_dict_block_rejected_by_validator(self) -> None:
        with self.assertRaises(BedrockValidationError):
            validate_converse_request(
                "claude",
                {
                    "system": ["raw string not allowed"],
                    "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                },
            )

    def test_no_mixed_case_typo_key_in_default_http_status(self) -> None:
        self.assertNotIn("modelerrorException", DEFAULT_HTTP_STATUS)
        self.assertEqual(DEFAULT_HTTP_STATUS["modelerrorexception"], 424)


if __name__ == "__main__":
    unittest.main()
