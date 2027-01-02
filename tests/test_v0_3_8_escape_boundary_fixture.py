"""Tests for v0.3.8 standalone JSON escape-boundary streaming fixture."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

import converse_local
from converse_local.cassette import CassetteStore, rechunk_stream_events
from converse_local.config import ServerConfig
from converse_local.eventstream import decode_frames
from converse_local.pytest_plugin import ConverseLocalServer

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "examples" / "fixtures" / "escape_boundary"

EXPECTED_ARGS = {
    "quote": 'say "hi"',
    "lines": "line1\nline2",
    "unicode": "<tag> café",
    "path": "C:\\tmp\\file",
}


def _load_fixture_request() -> tuple[str, dict]:
    store = CassetteStore(FIXTURE_DIR)
    entries = list(store._entries.values())
    assert len(entries) == 1
    entry = entries[0]
    assert entry.endpoint == "converse-stream"
    return entry.model_id, entry.request


def test_version_is_0_3_8() -> None:
    assert converse_local.__version__ == "0.3.8"


def test_escape_boundary_fixture_direct_replay_splits_right_after_backslash() -> None:
    model_id, request_payload = _load_fixture_request()
    cfg = ServerConfig(
        cassette_dir=FIXTURE_DIR,
        cassette_mode="replay",
    )
    with ConverseLocalServer(cfg) as srv:
        resp = httpx.post(
            f"{srv.endpoint_url}/model/{model_id}/converse-stream",
            json=request_payload,
            timeout=10.0,
        )
        assert resp.status_code == 200
        frames = decode_frames(resp.content)

    starts = [f for f in frames if f.event_type == "contentBlockStart"]
    stops = [f for f in frames if f.event_type == "contentBlockStop"]
    deltas = [
        f.json()["delta"]["toolUse"]["input"]
        for f in frames
        if f.event_type == "contentBlockDelta" and "toolUse" in f.json().get("delta", {})
    ]

    assert len(starts) == 1
    assert len(stops) == 1
    assert len(deltas) == 6

    # Verify exact backslash-split boundaries across consecutive frames
    assert deltas[0].endswith("\\") and deltas[1].startswith('"')
    assert deltas[1].endswith("\\") and deltas[2].startswith("n")
    assert deltas[2].endswith("\\") and deltas[3].startswith("u003c")
    assert deltas[3].endswith("\\u00") and deltas[4].startswith("e9")
    assert deltas[4].endswith("\\") and deltas[5].startswith("\\")

    assert json.loads("".join(deltas)) == EXPECTED_ARGS


def test_escape_boundary_fixture_rechunk_offsets_1char_and_reset() -> None:
    model_id, request_payload = _load_fixture_request()
    cfg = ServerConfig(
        cassette_dir=FIXTURE_DIR,
        cassette_mode="replay",
    )
    with ConverseLocalServer(cfg) as srv:
        # 1. Worst-case 1-character streaming splits every escape sequence
        srv.set_replay_boundaries(chunk_size=1)
        r_one = httpx.post(
            f"{srv.endpoint_url}/model/{model_id}/converse-stream",
            json=request_payload,
            timeout=10.0,
        )
        assert r_one.status_code == 200
        d_one = [
            f.json()["delta"]["toolUse"]["input"]
            for f in decode_frames(r_one.content)
            if f.event_type == "contentBlockDelta"
        ]
        assert all(len(ch) == 1 for ch in d_one)
        raw_json = "".join(d_one)
        assert json.loads(raw_json) == EXPECTED_ARGS

        # 2. Target exact offsets immediately after every backslash in raw_json
        backslash_offsets = [i + 1 for i, ch in enumerate(raw_json) if ch == "\\"]
        assert len(backslash_offsets) >= 5
        srv.set_replay_boundaries(split_offsets=backslash_offsets)
        r_bs = httpx.post(
            f"{srv.endpoint_url}/model/{model_id}/converse-stream",
            json=request_payload,
            timeout=10.0,
        )
        assert r_bs.status_code == 200
        d_bs = [
            f.json()["delta"]["toolUse"]["input"]
            for f in decode_frames(r_bs.content)
            if f.event_type == "contentBlockDelta"
        ]
        assert len(d_bs) == len(backslash_offsets) + 1
        assert all(chunk.endswith("\\") for chunk in d_bs[:-1])
        assert "".join(d_bs) == raw_json

        # 3. Reset restores original 6-chunk fixture boundaries
        srv.set_replay_boundaries()
        r_reset = httpx.post(
            f"{srv.endpoint_url}/model/{model_id}/converse-stream",
            json=request_payload,
            timeout=10.0,
        )
        assert r_reset.status_code == 200
        d_reset = [
            f.json()["delta"]["toolUse"]["input"]
            for f in decode_frames(r_reset.content)
            if f.event_type == "contentBlockDelta"
        ]
        assert len(d_reset) == 6
        assert "".join(d_reset) == raw_json


def test_rechunk_surrogate_pair_and_multibyte_utf8_backslash_splits() -> None:
    raw = '{"emoji":"\\ud83d\\ude80","city":"Токио 🗼","escaped":"a\\\\b\\tc"}'
    events = [
        (
            "contentBlockStart",
            {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "t_u", "name": "f"}}},
        ),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": raw}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
    ]
    # Split right after every backslash (including inside surrogate pair \ud83d\ude80)
    offsets = [i + 1 for i, ch in enumerate(raw) if ch == "\\"]
    out = rechunk_stream_events(events, split_offsets=offsets)
    deltas = [p["delta"]["toolUse"]["input"] for t, p in out if t == "contentBlockDelta"]
    assert all(ch.endswith("\\") for ch in deltas[:-1])
    assert "".join(deltas) == raw
    parsed = json.loads("".join(deltas))
    assert parsed == {"emoji": "🚀", "city": "Токио 🗼", "escaped": "a\\b\tc"}


def test_deterministic_json_depth_limit_128() -> None:
    import pytest

    from converse_local._json_safe import MAX_JSON_DEPTH, safe_json_loads

    assert MAX_JSON_DEPTH == 128

    # Exactly 128 nested objects passes
    ok_128 = ('{"a":' * 128) + "1" + ("}" * 128)
    assert isinstance(safe_json_loads(ok_128), dict)

    # 129 nested objects rejected deterministically (regardless of Python recursion limit)
    too_deep = ('{"a":' * 129) + "1" + ("}" * 129)
    with pytest.raises(ValueError, match="nesting depth"):
        safe_json_loads(too_deep)

    # Braces inside quoted strings (with escaped quotes/backslashes) do not count toward depth
    braces_in_str = '{"s":"' + ("{" * 500) + '\\"}"}'
    assert safe_json_loads(braces_in_str)["s"].startswith("{{{")
