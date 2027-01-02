"""Tests for replay-time stream boundary re-chunking (v0.3.7)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from converse_local import (
    ConverseLocalServer,
    RouteConfig,
    ServerConfig,
    decode_frames,
    load_config,
    rechunk_stream_events,
)
from converse_local.cli import main as cli_main
from converse_local.server import create_app


def _sample_tool_stream(input_json: str = '{"city":"Austin","units":"metric"}') -> list[tuple[str, dict]]:
    return [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockStart", {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t1", "name": "get_weather"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": input_json}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "tool_use"}),
        ("metadata", {"usage": {"inputTokens": 10, "outputTokens": 12, "totalTokens": 22}}),
    ]


def test_rechunk_fixed_chunk_size_preserves_single_invocation_and_exact_json() -> None:
    orig_json = '{"city":"Austin","units":"metric"}'
    events = _sample_tool_stream(orig_json)
    out = rechunk_stream_events(events, chunk_size=5)

    starts = [p for t, p in out if t == "contentBlockStart"]
    stops = [p for t, p in out if t == "contentBlockStop"]
    deltas = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta"]

    assert len(starts) == 1
    assert len(stops) == 1
    assert len(deltas) == 7  # 34 chars / 5 -> 7 chunks
    assert all(len(d) <= 5 for d in deltas)
    assert "".join(deltas) == orig_json
    assert json.loads("".join(deltas)) == {"city": "Austin", "units": "metric"}


def test_rechunk_split_offsets_unsorted_and_out_of_range() -> None:
    orig_json = '{"a":1,"b":2}'
    events = _sample_tool_stream(orig_json)
    out = rechunk_stream_events(events, split_offsets=[99, 6, 2, 6])

    deltas = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta"]
    assert deltas == ['{"', 'a":1', ',"b":2}']
    assert "".join(deltas) == orig_json


def test_rechunk_coalesces_already_split_deltas_before_reslicing() -> None:
    events = [
        ("contentBlockStart", {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t1", "name": "fn"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '{"k":'}}}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": '123}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
    ]
    out = rechunk_stream_events(events, split_offsets=[3, 7])
    deltas = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta"]
    assert deltas == ['{"k', '":12', '3}']
    assert "".join(deltas) == '{"k":123}'


def test_rechunk_parallel_tool_calls_and_non_tool_deltas_isolated() -> None:
    events = [
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Thinking..."}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("contentBlockStart", {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "t1", "name": "f1"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"x":1}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 1}),
        ("contentBlockStart", {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "t2", "name": "f2"}}}),
        ("contentBlockDelta", {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"y":2}'}}}),
        ("contentBlockStop", {"contentBlockIndex": 2}),
        ("messageStop", {"stopReason": "tool_use"}),
    ]
    out = rechunk_stream_events(events, chunk_size=3)

    text_deltas = [p["delta"]["text"] for t, p in out if t == "contentBlockDelta" and "text" in p["delta"]]
    assert text_deltas == ["Thinking..."]

    b1 = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta" and p["contentBlockIndex"] == 1]
    b2 = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta" and p["contentBlockIndex"] == 2]
    assert b1 == ['{"x', '":1', '}']
    assert b2 == ['{"y', '":2', '}']


def test_rechunk_empty_input_preserved_and_original_not_mutated() -> None:
    events = _sample_tool_stream("")
    snapshot = json.dumps(events)
    out = rechunk_stream_events(events, chunk_size=2)
    deltas = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta"]
    assert deltas == [""]
    assert json.dumps(events) == snapshot


def test_rechunk_validation_errors() -> None:
    events = _sample_tool_stream()
    with pytest.raises(ValueError):
        rechunk_stream_events(events, chunk_size=0)
    with pytest.raises(ValueError):
        rechunk_stream_events(events, chunk_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rechunk_stream_events(events, split_offsets=[0])
    with pytest.raises(ValueError):
        rechunk_stream_events(events, split_offsets=[-2])
    with pytest.raises(ValueError):
        rechunk_stream_events(events, chunk_size=4, split_offsets=[2, 6])


def test_e2e_record_once_replay_with_different_stream_boundaries(tmp_path: Path) -> None:
    cassette_dir = tmp_path / "cassettes"
    tool_args = {"query": "bed_rock_stream", "limit": 5, "nested": {"ok": True}}
    req_body = {
        "messages": [{"role": "user", "content": [{"text": "run tool"}]}],
        "toolConfig": {
            "tools": [
                {
                    "toolSpec": {
                        "name": "search_docs",
                        "description": "Search docs",
                        "inputSchema": {"json": {"type": "object"}},
                    }
                }
            ]
        },
    }

    # 1. Record once in mock mode
    rec_cfg = ServerConfig(
        cassette_dir=cassette_dir,
        cassette_mode="record",
        routes=[
            RouteConfig(
                model_pattern="*",
                mode="mock",
                mock_reply="",
                mock_tool_calls=[{"name": "search_docs", "toolUseId": "tool_01", "input": tool_args}],
            )
        ],
    )
    with ConverseLocalServer(rec_cfg) as srv:
        resp = httpx.post(
            f"{srv.endpoint_url}/model/anthropic.claude-3-5-sonnet/converse-stream",
            json=req_body,
            trust_env=False,
        )
        assert resp.status_code == 200

    # 2. Replay twice with completely different stream boundaries on the same cassette
    replay_cfg = ServerConfig(cassette_dir=cassette_dir, cassette_mode="replay")
    with ConverseLocalServer(replay_cfg) as srv:
        # First replay: fixed 4-char chunks
        srv.set_replay_boundaries(chunk_size=4)
        r1 = httpx.post(
            f"{srv.endpoint_url}/model/anthropic.claude-3-5-sonnet/converse-stream",
            json=req_body,
            trust_env=False,
        )
        assert r1.status_code == 200
        frames1 = decode_frames(r1.content)
        starts1 = [f for f in frames1 if f.headers.get(":event-type") == "contentBlockStart"]
        stops1 = [f for f in frames1 if f.headers.get(":event-type") == "contentBlockStop"]
        deltas1 = [
            json.loads(f.payload)["delta"]["toolUse"]["input"]
            for f in frames1
            if f.headers.get(":event-type") == "contentBlockDelta"
            and "toolUse" in json.loads(f.payload).get("delta", {})
        ]
        assert len(starts1) == 1
        assert len(stops1) == 1
        assert len(deltas1) > 5
        assert json.loads("".join(deltas1)) == tool_args

        # Second replay: custom split offsets
        srv.set_replay_boundaries(split_offsets=[1, 7, 19])
        r2 = httpx.post(
            f"{srv.endpoint_url}/model/anthropic.claude-3-5-sonnet/converse-stream",
            json=req_body,
            trust_env=False,
        )
        assert r2.status_code == 200
        frames2 = decode_frames(r2.content)
        deltas2 = [
            json.loads(f.payload)["delta"]["toolUse"]["input"]
            for f in frames2
            if f.headers.get(":event-type") == "contentBlockDelta"
            and "toolUse" in json.loads(f.payload).get("delta", {})
        ]
        assert len(deltas2) == 4
        assert len(deltas2[0]) == 1
        assert len(deltas2[1]) == 6
        assert len(deltas2[2]) == 12
        assert json.loads("".join(deltas2)) == tool_args


def test_toml_and_cli_validation_for_replay_boundaries(tmp_path: Path) -> None:
    toml_path = tmp_path / "good.toml"
    toml_path.write_text(
        'cassette_mode = "replay"\nreplay_split_offsets = [12, 3, 7]\n',
        encoding="utf-8",
    )
    cfg = load_config(toml_path)
    assert cfg.replay_split_offsets == (3, 7, 12)
    assert cfg.replay_chunk_size is None

    bad_both = tmp_path / "both.toml"
    bad_both.write_text(
        'replay_chunk_size = 4\nreplay_split_offsets = [2, 6]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_config(bad_both)

    with pytest.raises(ValueError):
        create_app(ServerConfig(replay_chunk_size=0))

    assert cli_main(["serve", "--replay-chunk-size", "0"]) == 2
    assert cli_main(["serve", "--replay-split-offsets", "abc"]) == 2
    assert cli_main(["serve", "--replay-chunk-size", "4", "--replay-split-offsets", "2,5"]) == 2
