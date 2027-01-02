"""Stage 2 regression & anti-laziness coverage tests for converse-local v0.3.7."""

from __future__ import annotations

import asyncio
import struct
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from converse_local import server as server_mod
from converse_local.cassette import CassetteStore, rechunk_stream_events
from converse_local.chaos import parse_inject_spec
from converse_local.cli import main as cli_main
from converse_local.config import ChaosRule, RouteConfig, ServerConfig, load_config
from converse_local.eventstream import (
    MAX_HEADERS_LEN,
    EventStreamError,
    decode_frames,
    encode_frame,
    encode_headers,
)
from converse_local.guardrails import GuardrailPolicy
from converse_local.pytest_plugin import ConverseLocalServer
from converse_local.server import _iter_bounded_sse_lines, _read_bounded_body, create_app
from converse_local.translator import (
    iter_openai_sse_to_bedrock_events,
    openai_to_bedrock_response,
)
from converse_local.validator import BedrockValidationError, validate_converse_request


def test_sync_guardrail_blocks_interleaved_content_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    def _interleaved(*_args, **_kwargs):
        return [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockStart", {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t0", "name": "f0"}}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"a":"safe"}'}}}),
            ("contentBlockStart", {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "f1"}}}),
            ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"b":"FORBIDDEN"}'}}}),
            ("contentBlockStop", {"contentBlockIndex": 1}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "tool_use"}),
        ]

    monkeypatch.setattr(server_mod, "build_mock_stream_events", _interleaved)
    cfg = ServerConfig(guardrail_policy=GuardrailPolicy(blocked_terms=["FORBIDDEN"]))
    with ConverseLocalServer(cfg) as srv, httpx.Client(trust_env=False, timeout=5.0) as client:
        resp = client.post(
            f"{srv.endpoint_url}/model/claude-test/converse-stream",
            json={
                "messages": [{"role": "user", "content": [{"text": "go"}]}],
                "guardrailConfig": {
                    "guardrailIdentifier": "g1",
                    "guardrailVersion": "1",
                    "streamProcessingMode": "sync",
                },
            },
        )
        assert resp.status_code == 200
        frames = decode_frames(resp.content)
        raw_payloads = b"".join(fr.payload for fr in frames)
        assert b"FORBIDDEN" not in raw_payloads
        stops = [fr.json()["stopReason"] for fr in frames if fr.event_type == "messageStop"]
        assert stops == ["guardrail_intervened"]


def test_async_guardrail_catches_long_blocked_term_over_2048_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_term = "SECRET_" + ("A" * 2100) + "_END"
    chunks = [long_term[i : i + 100] for i in range(0, len(long_term), 100)]

    def _long_stream(*_args, **_kwargs):
        evs = [("messageStart", {"role": "assistant"})]
        for ch in chunks:
            evs.append(("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": ch}}))
        evs.append(("contentBlockStop", {"contentBlockIndex": 0}))
        evs.append(("messageStop", {"stopReason": "end_turn"}))
        return evs

    monkeypatch.setattr(server_mod, "build_mock_stream_events", _long_stream)
    cfg = ServerConfig(guardrail_policy=GuardrailPolicy(blocked_terms=[long_term]))
    with ConverseLocalServer(cfg) as srv, httpx.Client(trust_env=False, timeout=5.0) as client:
        resp = client.post(
            f"{srv.endpoint_url}/model/claude-test/converse-stream",
            json={
                "messages": [{"role": "user", "content": [{"text": "go"}]}],
                "guardrailConfig": {
                    "guardrailIdentifier": "g1",
                    "guardrailVersion": "1",
                    "streamProcessingMode": "async",
                },
            },
        )
        frames = decode_frames(resp.content)
        stops = [fr.json()["stopReason"] for fr in frames if fr.event_type == "messageStop"]
        assert stops == ["guardrail_intervened"]


def test_sync_guardrail_catches_secret_past_max_guard_chars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_mod, "MAX_STREAM_GUARD_CHARS", 128)

    def _big_stream(*_args, **_kwargs):
        return [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "A" * 150}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "LEAK_SECRET"}}),
            ("contentBlockStop", {"contentBlockIndex": 0}),
            ("messageStop", {"stopReason": "end_turn"}),
        ]

    monkeypatch.setattr(server_mod, "build_mock_stream_events", _big_stream)
    cfg = ServerConfig(guardrail_policy=GuardrailPolicy(blocked_terms=["LEAK_SECRET"]))
    with ConverseLocalServer(cfg) as srv, httpx.Client(trust_env=False, timeout=5.0) as client:
        resp = client.post(
            f"{srv.endpoint_url}/model/claude-test/converse-stream",
            json={
                "messages": [{"role": "user", "content": [{"text": "go"}]}],
                "guardrailConfig": {
                    "guardrailIdentifier": "g1",
                    "guardrailVersion": "1",
                    "streamProcessingMode": "sync",
                },
            },
        )
        frames = decode_frames(resp.content)
        assert b"LEAK_SECRET" not in b"".join(fr.payload for fr in frames)
        stops = [fr.json()["stopReason"] for fr in frames if fr.event_type == "messageStop"]
        assert stops == ["guardrail_intervened"]


def test_mid_err_after_chunks_with_rechunked_replay_and_upstream_400_preservation(
    tmp_path: Path,
) -> None:
    cfg = ServerConfig(
        cassette_dir=tmp_path,
        cassette_mode="auto",
        routes=[
            RouteConfig(
                model_pattern="bad-upstream*",
                mode="bridge",
                upstream_url="http://169.254.169.254/v1",
            ),
            RouteConfig(
                model_pattern="*",
                mode="mock",
                mock_reply="",
                mock_tool_calls=[{"name": "lookup", "input": {"city": "Dallas", "units": "metric"}}],
            ),
        ],
    )
    body = {"messages": [{"role": "user", "content": [{"text": "weather?"}]}]}
    with ConverseLocalServer(cfg) as srv, httpx.Client(trust_env=False, timeout=5.0) as client:
        # Record cassette
        r0 = client.post(f"{srv.endpoint_url}/model/claude-test/converse-stream", json=body)
        assert r0.status_code == 200

        # Inject one-shot mid-stream error after 2 chunks
        srv.inject_error("throttlingException", after_chunks=2, hits=1)

        # Invalid upstream URL (400) must NOT consume mid_err OR pollute cache_auditor
        r_bad = client.post(
            f"{srv.endpoint_url}/model/bad-upstream-1/converse-stream",
            json={
                "system": [{"text": "X" * 200}, {"cachePoint": {"type": "default"}}],
                "messages": [{"role": "user", "content": [{"text": "hi"}]}],
            },
        )
        assert r_bad.status_code == 400
        assert srv.cache_stats()["misses"] == 0

        # Rechunked replay triggers mid_err after exactly 2 rechunked deltas
        srv.set_replay_boundaries(chunk_size=3)
        r_mid = client.post(f"{srv.endpoint_url}/model/claude-test/converse-stream", json=body)
        assert r_mid.status_code == 200
        frames = decode_frames(r_mid.content)
        deltas = [fr for fr in frames if fr.event_type == "contentBlockDelta"]
        excs = [fr for fr in frames if fr.message_type == "exception"]
        assert len(deltas) == 2
        assert len(excs) == 1
        assert excs[0].exception_type == "throttlingException"


def test_bounded_body_and_sse_preallocation_and_recording_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeResp:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def aiter_bytes(self):
            for ch in self._chunks:
                yield ch

    async def _run() -> None:
        with pytest.raises(ValueError, match="exceeds maximum size"):
            await _read_bounded_body(_FakeResp([b"1234", b"5678"]), max_bytes=6)  # type: ignore[arg-type]

        # nl_in_chunk != -1 overflow branch
        with pytest.raises(ValueError, match="SSE line exceeds"):
            async for _ in _iter_bounded_sse_lines(
                _FakeResp([b"a" * 20, (b"b" * 40) + b"\nshort\n"]), max_line_bytes=30  # type: ignore[arg-type]
            ):
                pass

    asyncio.run(_run())

    # recording_overflow emits warning and skips recording
    monkeypatch.setattr(server_mod, "MAX_STREAM_RECORDED_EVENTS", 2)
    cfg = ServerConfig(
        cassette_dir=tmp_path,
        cassette_mode="record",
        routes=[RouteConfig(model_pattern="*", mode="mock", mock_reply="hello world")],
    )
    with ConverseLocalServer(cfg) as srv, httpx.Client(trust_env=False, timeout=5.0) as client:
        r = client.post(
            f"{srv.endpoint_url}/model/claude-test/converse-stream",
            json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
        )
        assert r.status_code == 200
        stats = client.get(f"{srv.endpoint_url}/_converse_local/stats").json()
        assert any("Cassette recording skipped" in w for w in stats["validation_warnings"])
        assert not (tmp_path / "converse_cassettes.jsonl").exists()


def test_translator_sync_and_stream_edge_cases() -> None:
    # Malformed upstream JSON & unhashable finish_reason in sync translator
    for weird in (
        {"choices": "oops"},
        {"choices": [None]},
        {"choices": [{"message": "oops"}]},
        {"choices": [{"message": {"tool_calls": ["bad", {"id": "1", "function": "bad"}]}}]},
        {"choices": [{"message": {"content": "ok"}, "finish_reason": {"x": 1}}], "usage": "bad"},
    ):
        res = openai_to_bedrock_response(weird)  # type: ignore[arg-type]
        assert res["stopReason"] in ("end_turn", "tool_use")

    # Partial <think> flush on explicit reasoning flip + missing tool_calls index + bool index + empty stream
    async def _sse_think_flip():
        yield 'data: {"choices":[{"delta":{"content":"<thi"}}]}'
        yield 'data: {"choices":[{"delta":{"reasoning_content":"explicit"}}]}'
        yield 'data: {"choices":[{"delta":{"content":"final"}}]}'
        yield "data: [DONE]"

    async def _sse_seq_tools():
        yield 'data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1","function":{"name":"toolA","arguments":"{\\"a\\":1}"}}]}}]}'
        yield 'data: {"choices":[{"delta":{"tool_calls":[{"id":"call_2","function":{"name":"toolB","arguments":"{\\"b\\":2}"}}]}}]}'
        yield "data: [DONE]"

    async def _sse_empty():
        yield "data: [DONE]"

    async def _collect(gen):
        return [ev async for ev in iter_openai_sse_to_bedrock_events(gen)]

    ev_flip = asyncio.run(_collect(_sse_think_flip()))
    texts = [p["delta"]["text"] for t, p in ev_flip if t == "contentBlockDelta" and "text" in p["delta"]]
    assert "<thi" in "".join(texts) and "final" in "".join(texts)

    ev_tools = asyncio.run(_collect(_sse_seq_tools()))
    starts = [p["start"]["toolUse"]["name"] for t, p in ev_tools if t == "contentBlockStart"]
    assert starts == ["toolA", "toolB"]

    ev_empty = asyncio.run(_collect(_sse_empty()))
    assert any(t == "contentBlockDelta" and p["delta"].get("text") == "" for t, p in ev_empty)


def test_eventstream_128kib_limits_and_cassette_rollback_and_negative_index(
    tmp_path: Path,
) -> None:
    # encode_headers > 128 KiB rejected
    big_headers = {f"h{i}": "x" * 1000 for i in range(135)}
    with pytest.raises(EventStreamError, match="exceeds maximum"):
        encode_headers(big_headers)

    # encode_frame rejects non-bytes payload
    with pytest.raises(EventStreamError, match="Payload must be bytes"):
        encode_frame({}, "not-bytes")  # type: ignore[arg-type]

    # decode_frames rejects headers_len > MAX_HEADERS_LEN
    over_len = MAX_HEADERS_LEN + 16
    total_len = 12 + over_len + 4
    prelude_wo = struct.pack("!II", total_len, over_len)
    prelude = prelude_wo + struct.pack("!I", zlib.crc32(prelude_wo) & 0xFFFFFFFF)
    body = prelude + (b"\x00" * over_len)
    frame = body + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
    with pytest.raises(EventStreamError, match="exceeds maximum"):
        decode_frames(frame)

    # CassetteStore rejects file path as cassette_dir
    not_dir = tmp_path / "a_file"
    not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        CassetteStore(not_dir)

    # CassetteStore.record disk write failure rolls back memory & cleans temp file
    cdir = tmp_path / "cassettes"
    store = CassetteStore(cdir)
    store.record("converse", "m1", {"a": 1}, {"v": 1})
    with patch("converse_local.cassette._replace_with_retry", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            store.record("converse", "m1", {"a": 1}, {"v": 2})
    assert store.get("converse", "m1", {"a": 1}).response == {"v": 1}  # type: ignore[union-attr]
    assert list(cdir.glob(".cassette_*.tmp")) == []

    # Negative contentBlockIndex not coalesced
    neg_evs = [
        ("contentBlockDelta", {"contentBlockIndex": -1, "delta": {"toolUse": {"input": '{"a":1}'}}}),
        ("contentBlockDelta", {"contentBlockIndex": -1, "delta": {"toolUse": {"input": '{"b":2}'}}}),
    ]
    out = rechunk_stream_events(neg_evs, chunk_size=4)
    assert [p["delta"]["toolUse"]["input"] for _, p in out] == ['{"a"', ":1}", '{"b"', ":2}"]


def test_cli_config_validator_chaos_and_plugin_stage2_hardening(tmp_path: Path) -> None:
    # CLI doctor handles malformed JSON and null models cleanly
    fake_resp = MagicMock(status_code=200)
    fake_resp.json.side_effect = ValueError("not json")
    with patch("converse_local.cli.httpx.Client.get", return_value=fake_resp):
        assert cli_main(["doctor"]) == 0

    fake_resp2 = MagicMock(status_code=200)
    fake_resp2.json.return_value = {"models": None}
    with patch("converse_local.cli.httpx.Client.get", return_value=fake_resp2):
        assert cli_main(["doctor"]) == 0

    # CLI rejects --cassette-mode replay without --cassette-dir, --model without --upstream
    assert cli_main(["serve", "--cassette-mode", "replay"]) == 2
    assert cli_main(["serve", "--model", "qwen3"]) == 2

    # create_app rejects cassette_mode != off without cassette_dir
    with pytest.raises(ValueError, match="cassette_dir is required"):
        create_app(ServerConfig(cassette_mode="replay", cassette_dir=None))

    # load_config rejects bridge route without upstream_url
    bad_bridge = tmp_path / "bridge.toml"
    bad_bridge.write_text('[[routes]]\nmodel_pattern = "*"\nmode = "bridge"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="upstream_url"):
        load_config(bad_bridge)

    # Validator rejects unhashable streamProcessingMode and non-str toolSpec.name
    with pytest.raises(BedrockValidationError):
        validate_converse_request(
            "claude",
            {
                "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                "guardrailConfig": {"streamProcessingMode": ["sync"]},
            },
        )
    with pytest.raises(BedrockValidationError):
        validate_converse_request(
            "claude",
            {
                "messages": [{"role": "user", "content": [{"text": "hi"}]}],
                "toolConfig": {"tools": [{"toolSpec": {"name": 123}}]},
            },
        )
    with pytest.raises(BedrockValidationError):
        validate_converse_request(
            "claude",
            {
                "messages": [{"role": "user", "content": [{"toolResult": {"toolUseId": "   "}}]}],
            },
        )

    # Chaos contextual ValueErrors for hits & latency
    with pytest.raises(ValueError, match="Invalid integer for remaining_hits"):
        parse_inject_spec("throttlingException:hits=abc")
    with pytest.raises(ValueError, match="Invalid integer for latency_ms"):
        parse_inject_spec("throttlingException:latency=xyz")

    # ConverseLocalServer deep-copies ChaosRule so caller config isn't mutated
    shared = ServerConfig(chaos_rules=[ChaosRule(error_type="throttlingException", remaining_hits=1)])
    s1 = ConverseLocalServer(shared)
    s2 = ConverseLocalServer(shared)
    assert s1.app.state.chaos.next_pre_response_error() is not None
    assert shared.chaos_rules[0].remaining_hits == 1
    assert s2.app.state.chaos.next_pre_response_error() is not None
    with pytest.raises(ValueError, match="hits must be >= 1"):
        s1.inject_error("throttlingException", hits=0)
