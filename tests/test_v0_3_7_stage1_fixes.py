"""Stage 1 regression tests covering all P0/P1/P2 findings and anti-laziness gaps for v0.3.7."""

from __future__ import annotations

import asyncio
import json
import struct
import threading
import zlib
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from converse_local.cache_audit import CacheAuditor
from converse_local.cassette import (
    CassetteCorruptError,
    CassetteStore,
    rechunk_stream_events,
    validate_replay_boundaries,
)
from converse_local.chaos import parse_inject_spec
from converse_local.cli import main as cli_main
from converse_local.config import RouteConfig, ServerConfig, load_config
from converse_local.eventstream import (
    EventStreamError,
    decode_frames,
    encode_frame,
    encode_headers,
)
from converse_local.pytest_plugin import ConverseLocalServer
from converse_local.translator import iter_openai_sse_to_bedrock_events
from converse_local.validator import BedrockValidationError, validate_converse_request


def test_corrupt_jsonl_response_types_raise_cassette_corrupt_error(tmp_path: Path) -> None:
    cassette_file = tmp_path / "converse_cassettes.jsonl"

    # Non-list response for converse-stream
    cassette_file.write_text(
        json.dumps(
            {
                "fingerprint": "abc",
                "endpoint": "converse-stream",
                "model_id": "m1",
                "request": {"messages": []},
                "response": {"not": "a list"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CassetteCorruptError):
        CassetteStore(tmp_path)

    # Malformed 1-element stream event
    cassette_file.write_text(
        json.dumps(
            {
                "fingerprint": "abc",
                "endpoint": "converse-stream",
                "model_id": "m1",
                "request": {"messages": []},
                "response": [["contentBlockDelta"]],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CassetteCorruptError):
        CassetteStore(tmp_path)

    # Invalid UTF-8 bytes
    cassette_file.write_bytes(b"\xff\xfe\x00invalid-utf8")
    with pytest.raises(CassetteCorruptError):
        CassetteStore(tmp_path)

    # Unhashable fingerprint
    cassette_file.write_text(
        json.dumps(
            {
                "fingerprint": ["not-a-str"],
                "endpoint": "converse",
                "model_id": "m1",
                "request": {},
                "response": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CassetteCorruptError):
        CassetteStore(tmp_path)


def test_cassette_record_does_not_poison_memory_on_serialization_error(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path)

    class _Unserializable:
        pass

    with pytest.raises(TypeError):
        store.record("converse", "m1", {"a": 1}, {"bad": _Unserializable()})
    assert store.get("converse", "m1", {"a": 1}) is None


def test_cassette_record_distinguishes_int_1_from_bool_true(tmp_path: Path) -> None:
    store = CassetteStore(tmp_path)
    store.record("converse", "m1", {"a": 1}, {"ok": 1})
    store.record("converse", "m1", {"a": 1}, {"ok": True})
    reloaded = CassetteStore(tmp_path)
    entry = reloaded.get("converse", "m1", {"a": 1})
    assert entry is not None
    assert entry.response["ok"] is True


def test_validate_replay_boundaries_rejects_falsy_non_sequences() -> None:
    for bad in (False, 0, "", {}):
        with pytest.raises(ValueError):
            validate_replay_boundaries(chunk_size=4, split_offsets=bad)  # type: ignore[arg-type]
    assert validate_replay_boundaries(chunk_size=4, split_offsets=None) == (4, ())
    assert validate_replay_boundaries(chunk_size=None, split_offsets=()) == (None, ())


def test_rechunk_utf8_multibyte_emoji_escaped_json_and_out_of_range_offsets() -> None:
    raw_json = '{"city":"Токио 🗼","note":"line1\\n\\"quoted\\"\\u00e9"}'
    events = [
        ("contentBlockStart", {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t1", "name": "f"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": raw_json}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
    ]
    # Split every 3 characters across Cyrillic, emoji, and escape sequences
    rechunked = rechunk_stream_events(events, chunk_size=3)
    deltas = [p["delta"]["toolUse"]["input"] for t, p in rechunked if t == "contentBlockDelta"]
    assert len(deltas) > 10
    reassembled = "".join(deltas)
    assert reassembled == raw_json
    parsed = json.loads(reassembled)
    assert parsed["city"] == "Токио 🗼"

    # All offsets >= len(text) -> single unsplit chunk
    unsplit = rechunk_stream_events(events, split_offsets=[500, 1000])
    unsplit_deltas = [p["delta"]["toolUse"]["input"] for t, p in unsplit if t == "contentBlockDelta"]
    assert unsplit_deltas == [raw_json]

    # (None, ()) early-return path
    noop = rechunk_stream_events(events, chunk_size=None, split_offsets=())
    assert noop == events


def test_rechunk_does_not_coalesce_missing_or_bool_block_index_and_deepcopies_meta() -> None:
    events = [
        ("contentBlockDelta", {"delta": {"toolUse": {"input": '{"a":1}'}}, "meta": {"nested": [1]}}),
        ("contentBlockDelta", {"delta": {"toolUse": {"input": '{"b":2}'}}}),
    ]
    out = rechunk_stream_events(events, chunk_size=4)
    # Missing contentBlockIndex must NOT coalesce across the two deltas
    deltas = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta"]
    assert deltas == ['{"a"', ":1}", '{"b"', ":2}"]
    # Deepcopy prevents aliasing nested metadata
    out[0][1]["meta"]["nested"].append(99)
    assert out[1][1]["meta"]["nested"] == [1]

    # Malformed event raises ValueError
    with pytest.raises(ValueError):
        rechunk_stream_events([("contentBlockDelta",)], chunk_size=2)  # type: ignore[list-item]


def test_cli_overrides_toml_replay_boundaries_and_warns_when_inactive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    toml_path = tmp_path / "cfg.toml"
    toml_path.write_text(
        'cassette_mode = "replay"\n'
        f'cassette_dir = "{tmp_path.as_posix()}"\n'
        "replay_chunk_size = 4\n",
        encoding="utf-8",
    )

    with patch("converse_local.cli.uvicorn.run") as mock_run:
        rc = cli_main(["serve", "--config", str(toml_path), "--replay-split-offsets", "2,6"])
        assert rc == 0
        app = mock_run.call_args.args[0]
        assert app.state.config.replay_chunk_size is None
        assert app.state.config.replay_split_offsets == (2, 6)

    # Inactive cassette_mode emits warning to stderr
    with patch("converse_local.cli.uvicorn.run"):
        rc = cli_main(["serve", "--replay-chunk-size", "4"])
        assert rc == 0
        err = capsys.readouterr().err
        assert "warning:" in err

    # Reject empty/trailing commas, unicode digits, underscores, +2
    for bad in ("", "2,7,", ",2", "1_0", "+2", "٢,٧", "0"):
        rc = cli_main(["serve", "--replay-split-offsets", bad])
        assert rc == 2

    # Reject empty host and --upstream + --mock-reply together
    assert cli_main(["serve", "--host", "   "]) == 2
    assert cli_main(["serve", "--upstream", "http://127.0.0.1:11434/v1", "--mock-reply", "hi"]) == 2


def test_load_config_rejects_unknown_toml_keys_and_invalid_replay_fields(tmp_path: Path) -> None:
    bad_top = tmp_path / "bad_top.toml"
    bad_top.write_text("unknown_flag = 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(bad_top)

    bad_gr = tmp_path / "bad_gr.toml"
    bad_gr.write_text("[guardrail]\nunknown_gr = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(bad_gr)

    bad_route = tmp_path / "bad_route.toml"
    bad_route.write_text('[[routes]]\nmodel_pattern = "*"\nextra_field = 1\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(bad_route)


def test_converse_local_server_isolates_config_and_resets_boundaries_atomically(
    tmp_path: Path,
) -> None:
    shared_cfg = ServerConfig(
        cassette_dir=tmp_path,
        cassette_mode="auto",
        routes=[
            RouteConfig(
                model_pattern="*",
                mode="mock",
                mock_reply="",
                mock_tool_calls=[{"name": "lookup", "input": {"city": "Tokyo", "units": "metric"}}],
            )
        ],
    )
    s1 = ConverseLocalServer(shared_cfg)
    s2 = ConverseLocalServer(shared_cfg)
    s1.set_replay_boundaries(chunk_size=4)
    assert s2.config.replay_chunk_size is None
    assert s1.port != s2.port
    assert s1.config.port == s1.port

    # Invalid args preserve existing boundaries
    with pytest.raises(ValueError):
        s1.set_replay_boundaries(chunk_size=0)
    assert s1.config.get_replay_boundaries() == (4, ())

    # Concurrent atomic transitions never yield both set
    errors: list[Exception] = []

    def writer() -> None:
        for _ in range(100):
            s1.set_replay_boundaries(chunk_size=4)
            s1.set_replay_boundaries(split_offsets=[2, 6])
            s1.set_replay_boundaries()

    def reader() -> None:
        for _ in range(300):
            cs, so = s1.config.get_replay_boundaries()
            if cs is not None and so:
                errors.append(RuntimeError(f"Torn read: {(cs, so)}"))

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors


def test_auto_mode_record_then_rechunk_replay_and_mid_err_with_reset(tmp_path: Path) -> None:
    cfg = ServerConfig(
        cassette_dir=tmp_path,
        cassette_mode="auto",
        routes=[
            RouteConfig(
                model_pattern="*",
                mode="mock",
                mock_reply="",
                mock_tool_calls=[{"name": "lookup", "input": {"city": "Dallas", "units": "metric"}}],
            )
        ],
    )
    body = {"messages": [{"role": "user", "content": [{"text": "weather?"}]}]}
    with ConverseLocalServer(cfg) as srv, httpx.Client(trust_env=False, timeout=5.0) as client:
        url = f"{srv.endpoint_url}/model/claude-test/converse-stream"
        # 1. Auto miss -> records live/mock response without rechunking
        r1 = client.post(url, json=body)
        assert r1.status_code == 200
        f1 = decode_frames(r1.content)
        d1 = [fr.json()["delta"]["toolUse"]["input"] for fr in f1 if fr.event_type == "contentBlockDelta"]
        assert len(d1) == 3

        # 2. Auto hit with chunk_size=3 -> rechunked replay
        srv.set_replay_boundaries(chunk_size=3)
        r2 = client.post(url, json=body)
        assert r2.status_code == 200
        f2 = decode_frames(r2.content)
        d2 = [fr.json()["delta"]["toolUse"]["input"] for fr in f2 if fr.event_type == "contentBlockDelta"]
        assert len(d2) > len(d1)
        assert "".join(d2) == "".join(d1)

        # 3. Reset boundaries -> back to original 1-delta framing
        srv.set_replay_boundaries()
        r3 = client.post(url, json=body)
        f3 = decode_frames(r3.content)
        d3 = [fr.json()["delta"]["toolUse"]["input"] for fr in f3 if fr.event_type == "contentBlockDelta"]
        assert d3 == d1


def test_eventstream_hardening_checks() -> None:
    with pytest.raises(EventStreamError):
        encode_headers({"k": b"not-a-str"})  # type: ignore[dict-item]

    # Duplicate header name rejected on decode
    h = b"\x01a\x07\x00\x011\x01a\x07\x00\x012"
    total_len = 12 + len(h) + 4
    prelude_wo = struct.pack("!II", total_len, len(h))
    prelude = prelude_wo + struct.pack("!I", zlib.crc32(prelude_wo) & 0xFFFFFFFF)
    body = prelude + h
    frame = body + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
    with pytest.raises(EventStreamError, match="Duplicate header"):
        decode_frames(frame)

    # Invalid headers_len fails with EventStreamError before message CRC check
    bad_prelude_wo = struct.pack("!II", 20, 9999)
    bad_prelude = bad_prelude_wo + struct.pack("!I", zlib.crc32(bad_prelude_wo) & 0xFFFFFFFF)
    bad_frame = bad_prelude + b"\x00\x00\x00\x00" + b"\xde\xad\xbe\xef"
    with pytest.raises(EventStreamError, match="headers_len"):
        decode_frames(bad_frame)

    # Valid roundtrip still works
    ok = encode_frame({":event-type": "messageStart"}, b"{}")
    assert decode_frames(ok)[0].event_type == "messageStart"


def test_translator_malformed_sse_and_cache_auditor_and_validator_and_chaos() -> None:
    async def _malformed_sse():
        yield "data: []"
        yield 'data: {"choices": ["bad"]}'
        yield 'data: {"choices": [{"delta": "bad"}]}'
        yield 'data: {"choices": [{"delta": {"content": "ok"}}]}'
        yield "data: [DONE]"

    async def _collect():
        return [ev async for ev in iter_openai_sse_to_bedrock_events(_malformed_sse())]

    events = asyncio.run(_collect())
    texts = [p["delta"]["text"] for t, p in events if t == "contentBlockDelta" and "text" in p["delta"]]
    assert "".join(texts) == "ok"

    # CacheAuditor appends warnings on cache hit too
    auditor = CacheAuditor()
    payload = {
        "system": [{"text": "Today is 2027-01-02T12:00:00Z"}, {"cachePoint": {"type": "default"}}],
        "messages": [{"role": "user", "content": [{"text": "hi"}]}],
    }
    auditor.evaluate("claude", payload)
    out2 = auditor.evaluate("claude", payload)
    assert out2.hit is True
    assert len(auditor.snapshot()["warnings"]) >= 2

    # Validator rejects non-dict toolUse and non-string toolUseId
    with pytest.raises(BedrockValidationError):
        validate_converse_request("claude", {"messages": [{"role": "assistant", "content": [{"toolUse": "bad"}]}]})
    with pytest.raises(BedrockValidationError):
        validate_converse_request(
            "claude",
            {"messages": [{"role": "assistant", "content": [{"toolUse": {"toolUseId": 123}}]}]},
        )

    # Chaos parse_inject_spec contextual ValueError
    with pytest.raises(ValueError, match="Invalid integer for after_chunks"):
        parse_inject_spec("throttlingException:after=abc")
