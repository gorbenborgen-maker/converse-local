"""Deterministic secret-scrubbed JSONL cassette store for CI record/replay."""

from __future__ import annotations

import contextlib
import copy
import errno
import hashlib
import json
import os
import re
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from converse_local._json_safe import safe_json_loads

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None  # type: ignore[assignment]

SCRUBBED_HEADER_PREFIXES = (
    "authorization",
    "x-amz-",
    "cookie",
    "set-cookie",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "x-auth-token",
    "x-secret",
    "x-access-token",
)

SCRUBBED_HEADER_SUBSTRINGS = (
    "token",
    "secret",
    "key",
    "apikey",
    "auth",
    "bearer",
    "cookie",
    "session",
    "csrf",
    "password",
    "pwd",
    "pass",
    "credential",
    "jwt",
    "signature",
    "sig",
    "hmac",
    "cert",
)

_REQUIRED_ENTRY_KEYS = ("fingerprint", "endpoint", "model_id", "request", "response")

MAX_CASSETTE_FILE_BYTES = 64 * 1024 * 1024  # 64 MiB
MAX_CASSETTE_LINE_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_CASSETTE_ENTRIES = 100_000
MAX_RECHUNK_EVENTS = 100_000
_DIFF_VALUE_MAX_CHARS = 120

_SECRET_PREVIEW_RE = re.compile(
    r"(?:"
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bsk-[A-Za-z0-9_-]{8,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9_]{16,}\b"
    r"|\b\d{3}-\d{2}-\d{4}\b"
    r"|(?:Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"
    r")"
)

def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _preview_diff_value(value: Any) -> str:
    raw = repr(value)
    redacted = _SECRET_PREVIEW_RE.sub("[REDACTED]", raw)
    if len(redacted) > _DIFF_VALUE_MAX_CHARS:
        return redacted[: _DIFF_VALUE_MAX_CHARS - 3] + "..."
    return redacted


class CassetteMissError(KeyError):
    """Raised in strict replay mode when no matching cassette entry exists."""


class CassetteCorruptError(ValueError):
    """Raised when a persisted JSONL cassette file contains malformed or incomplete records."""


@dataclass
class CassetteEntry:
    fingerprint: str
    endpoint: str  # "converse" or "converse-stream"
    model_id: str
    request: dict[str, Any]
    response: Any  # dict for sync, list[[event_type, payload]] for stream


def scrub_headers(headers: dict[str, str]) -> dict[str, str]:
    """Remove all AWS SigV4, Bearer, API key, session, and credential headers before persistence."""
    cleaned: dict[str, str] = {}
    for k, v in headers.items():
        lowered = k.lower()
        if any(lowered.startswith(prefix) for prefix in SCRUBBED_HEADER_PREFIXES) or any(
            sub in lowered for sub in SCRUBBED_HEADER_SUBSTRINGS
        ):
            continue
        cleaned[k] = v
    return cleaned


def canonical_fingerprint(endpoint: str, model_id: str, payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint independent of SigV4 headers or key order."""
    canonical = json.dumps(
        {
            "endpoint": endpoint,
            "model_id": unquote(model_id),
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _escape_json_pointer_token(token: str) -> str:
    """Escape a JSON Pointer token per RFC 6901 ('~' -> '~0', '/' -> '~1')."""
    return token.replace("~", "~0").replace("/", "~1")


def json_pointer_diff(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Compute concise RFC 6901 JSON-pointer diffs between two JSON structures."""
    diffs: list[str] = []
    if type(expected) is not type(actual):
        diffs.append(f"{path or '/'}: type {type(expected).__name__} != {type(actual).__name__}")
        return diffs

    if isinstance(expected, dict):
        all_keys = sorted(set(expected.keys()) | set(actual.keys()))
        for key in all_keys:
            escaped = _escape_json_pointer_token(str(key))
            sub_path = f"{path}/{escaped}"
            if key not in expected:
                diffs.append(
                    f"{sub_path}: unexpected key in actual ({_preview_diff_value(actual[key])})"
                )
            elif key not in actual:
                diffs.append(
                    f"{sub_path}: missing key in actual (expected {_preview_diff_value(expected[key])})"
                )
            else:
                diffs.extend(json_pointer_diff(expected[key], actual[key], sub_path))
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            diffs.append(f"{path or '/'}: list length {len(expected)} != {len(actual)}")
        for idx in range(min(len(expected), len(actual))):
            diffs.extend(json_pointer_diff(expected[idx], actual[idx], f"{path}/{idx}"))
    elif expected != actual:
        diffs.append(
            f"{path or '/'}: {_preview_diff_value(expected)} != {_preview_diff_value(actual)}"
        )

    return diffs


def _validate_entry_fields(raw: dict[str, Any], path: Path, line_no: int) -> CassetteEntry:
    fingerprint = raw["fingerprint"]
    endpoint = raw["endpoint"]
    model_id = raw["model_id"]
    request = raw["request"]
    response = raw["response"]

    if not isinstance(fingerprint, str) or not fingerprint:
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: 'fingerprint' must be a non-empty string."
        )
    if not isinstance(endpoint, str) or not endpoint:
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: 'endpoint' must be a non-empty string."
        )
    if not isinstance(model_id, str) or not model_id:
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: 'model_id' must be a non-empty string."
        )
    if not isinstance(request, dict):
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: 'request' must be a JSON object."
        )
    if endpoint == "converse-stream":
        if not isinstance(response, list):
            raise CassetteCorruptError(
                f"Corrupt cassette JSONL in {path} line {line_no}: "
                "'response' for converse-stream must be a list of [event_type, payload] pairs."
            )
        for ev_idx, ev in enumerate(response):
            if (
                not isinstance(ev, list)
                or len(ev) != 2
                or not isinstance(ev[0], str)
                or not isinstance(ev[1], dict)
            ):
                raise CassetteCorruptError(
                    f"Corrupt cassette JSONL in {path} line {line_no}: "
                    f"response[{ev_idx}] must be [str, object]."
                )
    elif endpoint == "converse":
        if not isinstance(response, dict):
            raise CassetteCorruptError(
                f"Corrupt cassette JSONL in {path} line {line_no}: "
                "'response' for converse must be a JSON object."
            )
    else:
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: "
            f"unsupported endpoint {endpoint!r}; expected 'converse' or 'converse-stream'."
        )

    try:
        expected_fp = canonical_fingerprint(endpoint, model_id, request)
    except (TypeError, ValueError, RecursionError) as exc:
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: unhashable request ({exc})."
        ) from exc
    if fingerprint != expected_fp:
        raise CassetteCorruptError(
            f"Corrupt cassette JSONL in {path} line {line_no}: "
            f"fingerprint mismatch (possible tampered cassette)."
        )

    return CassetteEntry(
        fingerprint=fingerprint,
        endpoint=endpoint,
        model_id=model_id,
        request=request,
        response=response,
    )


def _parse_jsonl_entries(path: Path) -> dict[str, CassetteEntry]:
    entries: dict[str, CassetteEntry] = {}
    if path.is_symlink():
        raise CassetteCorruptError(
            f"Refusing to load symlinked cassette file: {path}"
        )
    if not path.exists():
        return entries
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(path), open_flags)
    except FileNotFoundError:
        return entries
    except OSError as exc:
        raise CassetteCorruptError(
            f"Cannot safely open cassette file {path}: {exc}"
        ) from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CassetteCorruptError(
                f"Refusing to load non-regular cassette file: {path}"
            )
        if st.st_size > MAX_CASSETTE_FILE_BYTES:
            raise CassetteCorruptError(
                f"Cassette file {path} exceeds maximum size of {MAX_CASSETTE_FILE_BYTES} bytes."
            )
        handle = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise

    total_read = 0
    with handle:
        for line_no, raw_bytes in enumerate(handle, start=1):
            total_read += len(raw_bytes)
            if total_read > MAX_CASSETTE_FILE_BYTES:
                raise CassetteCorruptError(
                    f"Cassette file {path} exceeds maximum size of {MAX_CASSETTE_FILE_BYTES} bytes."
                )
            if len(raw_bytes) > MAX_CASSETTE_LINE_BYTES:
                raise CassetteCorruptError(
                    f"Corrupt cassette JSONL in {path} line {line_no}: line exceeds {MAX_CASSETTE_LINE_BYTES} bytes."
                )
            try:
                line = raw_bytes.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise CassetteCorruptError(
                    f"Corrupt cassette JSONL in {path} line {line_no}: invalid UTF-8 ({exc})."
                ) from exc
            if not line:
                continue
            try:
                raw = safe_json_loads(line)
            except (json.JSONDecodeError, ValueError, RecursionError) as exc:
                raise CassetteCorruptError(
                    f"Corrupt cassette JSONL in {path} line {line_no}: {exc}"
                ) from exc
            if not isinstance(raw, dict):
                raise CassetteCorruptError(
                    f"Corrupt cassette JSONL in {path} line {line_no}: expected JSON object."
                )
            missing = [k for k in _REQUIRED_ENTRY_KEYS if k not in raw]
            if missing:
                raise CassetteCorruptError(
                    f"Corrupt cassette JSONL in {path} line {line_no}: missing keys {missing}."
                )
            entry = _validate_entry_fields(raw, path, line_no)
            if entry.fingerprint not in entries and len(entries) >= MAX_CASSETTE_ENTRIES:
                raise CassetteCorruptError(
                    f"Cassette file {path} exceeds maximum entry count of {MAX_CASSETTE_ENTRIES}."
                )
            entries[entry.fingerprint] = entry
    return entries


def _best_effort_chmod_0600(path: Path | str) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _replace_with_retry(src: str, dst: Path) -> None:
    """Replace dst with src, retrying transient Windows sharing violations."""
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:  # pragma: no cover - Windows transient file lock
            if attempt == 4:
                raise
            time.sleep(0.02 * (attempt + 1))


class CassetteStore:
    """Thread-safe JSONL cassette store with deduplication and field-level miss diffs."""

    def __init__(self, cassette_dir: Path) -> None:
        self.cassette_dir = Path(cassette_dir)
        if self.cassette_dir.is_symlink():
            raise CassetteCorruptError(
                f"Refusing to use symlinked cassette_dir: {self.cassette_dir}"
            )
        if self.cassette_dir.exists() and not self.cassette_dir.is_dir():
            raise NotADirectoryError(
                f"cassette_dir exists and is not a directory: {self.cassette_dir}"
            )
        self.cassette_file = self.cassette_dir / "converse_cassettes.jsonl"
        self._lock = threading.Lock()
        self._entries: dict[str, CassetteEntry] = {}
        self._load()

    def _load(self) -> None:
        self._entries = _parse_jsonl_entries(self.cassette_file)

    def get(self, endpoint: str, model_id: str, payload: dict[str, Any]) -> CassetteEntry | None:
        fp = canonical_fingerprint(endpoint, model_id, payload)
        with self._lock:
            return self._entries.get(fp)

    def get_or_raise_diff(
        self, endpoint: str, model_id: str, payload: dict[str, Any]
    ) -> CassetteEntry:
        fp = canonical_fingerprint(endpoint, model_id, payload)
        decoded = unquote(model_id)
        with self._lock:
            entry = self._entries.get(fp)
            if entry is not None:
                return entry
            candidates = [
                e for e in self._entries.values() if e.endpoint == endpoint and e.model_id == decoded
            ]

        if not candidates:
            raise CassetteMissError(
                f"Cassette miss for {endpoint} model={decoded!r} "
                f"(0 recorded entries for this model/endpoint)."
            )

        best_diff: list[str] | None = None
        for cand in candidates:
            diffs = json_pointer_diff(cand.request, payload)
            if best_diff is None or len(diffs) < len(best_diff):
                best_diff = diffs

        preview = "; ".join((best_diff or [])[:5])
        raise CassetteMissError(
            f"Cassette miss for {endpoint} model={decoded!r}. Closest request diff: {preview}"
        )

    def _serialize_entry(self, entry: CassetteEntry) -> str:
        return json.dumps(
            {
                "fingerprint": entry.fingerprint,
                "endpoint": entry.endpoint,
                "model_id": entry.model_id,
                "request": entry.request,
                "response": entry.response,
            },
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        lock_path = self.cassette_dir / "converse_cassettes.jsonl.lock"
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        if fcntl is not None:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | nofollow, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
            return

        if msvcrt is not None:  # pragma: no cover - Windows
            o_binary = getattr(os, "O_BINARY", 0)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | o_binary, 0o600)
            locked = False
            try:
                deadline = time.monotonic() + 10.0
                contention_errnos = (
                    errno.EACCES,
                    getattr(errno, "EDEADLOCK", errno.EACCES),
                    getattr(errno, "EAGAIN", errno.EACCES),
                )
                while True:
                    try:
                        if os.fstat(fd).st_size == 0:
                            os.lseek(fd, 0, os.SEEK_SET)
                            os.write(fd, b"0")
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as exc:
                        if exc.errno not in contention_errnos or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.01)
                yield
            finally:
                try:
                    if locked:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
                finally:
                    os.close(fd)
            return

        yield  # pragma: no cover

    def record(
        self, endpoint: str, model_id: str, payload: dict[str, Any], response: Any
    ) -> CassetteEntry:
        decoded = unquote(model_id)
        fp = canonical_fingerprint(endpoint, decoded, payload)
        entry = CassetteEntry(
            fingerprint=fp,
            endpoint=endpoint,
            model_id=decoded,
            request=payload,
            response=response,
        )
        # Validate schema and JSON serializability before acquiring locks or mutating memory
        _validate_entry_fields(
            {
                "fingerprint": fp,
                "endpoint": endpoint,
                "model_id": decoded,
                "request": payload,
                "response": response,
            },
            self.cassette_file,
            0,
        )
        serialized_entry = self._serialize_entry(entry)
        new_resp_canonical = _canonical_json(response)

        with self._lock:
            existing = self._entries.get(fp)
            if existing is not None and _canonical_json(existing.response) == new_resp_canonical:
                return existing

            self.cassette_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            is_update = existing is not None
            nofollow = getattr(os, "O_NOFOLLOW", 0)

            with self._file_lock():
                if is_update:
                    # Preserve fresher entries written concurrently by other store instances
                    disk_entries = _parse_jsonl_entries(self.cassette_file)
                    merged = dict(disk_entries)
                    merged[fp] = entry

                    lines = [self._serialize_entry(e) for e in merged.values()]
                    content = "\n".join(lines) + "\n"
                    tmp_path: str | None = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="w",
                            encoding="utf-8",
                            dir=self.cassette_dir,
                            prefix=".cassette_",
                            suffix=".tmp",
                            delete=False,
                        ) as tf:
                            tmp_path = tf.name
                            tf.write(content)
                            tf.flush()
                        _best_effort_chmod_0600(tmp_path)
                        _replace_with_retry(tmp_path, self.cassette_file)
                    except BaseException:
                        if tmp_path is not None:
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
                        raise
                    self._entries = merged
                else:
                    flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | nofollow
                    fd = os.open(self.cassette_file, flags, 0o600)
                    try:
                        fh = os.fdopen(fd, "a", encoding="utf-8")
                    except BaseException:
                        os.close(fd)
                        raise
                    with fh:
                        fh.write(serialized_entry + "\n")
                        fh.flush()
                    _best_effort_chmod_0600(self.cassette_file)
                    self._entries[fp] = entry
        return entry


def validate_replay_boundaries(
    *,
    chunk_size: int | None = None,
    split_offsets: tuple[int, ...] | list[int] | None = (),
) -> tuple[int | None, tuple[int, ...]]:
    """Validate replay-time tool-delta boundary settings."""
    if chunk_size is not None:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError(f"Invalid replay_chunk_size {chunk_size!r}; expected integer >= 1.")

    offsets_list: list[int] = []
    if split_offsets is not None:
        if not isinstance(split_offsets, (list, tuple)):
            raise ValueError(
                "Invalid replay_split_offsets; expected list or tuple of integers >= 1."
            )
        for off in split_offsets:
            if not isinstance(off, int) or isinstance(off, bool) or off < 1:
                raise ValueError(
                    f"Invalid replay_split_offsets entry {off!r}; expected integer >= 1."
                )
            offsets_list.append(off)

    if chunk_size is not None and offsets_list:
        raise ValueError("Specify either replay_chunk_size or replay_split_offsets, not both.")

    return chunk_size, tuple(sorted(set(offsets_list)))


def _is_valid_block_index(idx: Any) -> bool:
    return isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0


def _is_tool_input_delta(event_type: str, payload: Any) -> tuple[bool, int | None, str]:
    if event_type != "contentBlockDelta" or not isinstance(payload, dict):
        return False, None, ""
    delta = payload.get("delta")
    if not isinstance(delta, dict):
        return False, None, ""
    tool_use = delta.get("toolUse")
    if not isinstance(tool_use, dict):
        return False, None, ""
    inp = tool_use.get("input")
    if not isinstance(inp, str):
        return False, None, ""
    raw_idx = payload.get("contentBlockIndex")
    block_idx = raw_idx if _is_valid_block_index(raw_idx) else None
    return True, block_idx, inp


def _slice_tool_input(
    text: str,
    *,
    chunk_size: int | None,
    split_offsets: tuple[int, ...],
) -> list[str]:
    if not text:
        return [""]
    if split_offsets:
        cuts = [0] + [off for off in split_offsets if 0 < off < len(text)] + [len(text)]
        return [text[cuts[i] : cuts[i + 1]] for i in range(len(cuts) - 1) if cuts[i] < cuts[i + 1]]
    assert chunk_size is not None
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _unpack_event(ev: Any, index: int) -> tuple[str, dict[str, Any]]:
    if not isinstance(ev, (list, tuple)) or len(ev) != 2:
        raise ValueError(f"Malformed stream event at index {index}: expected 2-element (event_type, payload).")
    ev_type, ev_payload = ev[0], ev[1]
    if not isinstance(ev_type, str) or not isinstance(ev_payload, dict):
        raise ValueError(
            f"Malformed stream event at index {index}: expected (str, dict), "
            f"got ({type(ev_type).__name__}, {type(ev_payload).__name__})."
        )
    return ev_type, ev_payload


def rechunk_stream_events(
    events: list[tuple[str, dict[str, Any]]],
    *,
    chunk_size: int | None = None,
    split_offsets: tuple[int, ...] | list[int] | None = (),
) -> list[tuple[str, dict[str, Any]]]:
    """Re-slice replayed toolUse.input contentBlockDelta events at deterministic boundaries.

    Coalesces contiguous toolUse.input deltas sharing the same integer contentBlockIndex,
    preserves contentBlockStart/contentBlockStop framing (exact single invocation per tool block),
    and guarantees exact character-for-character equality of the concatenated JSON input string.
    """
    norm_chunk, norm_offsets = validate_replay_boundaries(
        chunk_size=chunk_size,
        split_offsets=split_offsets,
    )
    validated_events = [_unpack_event(ev, idx) for idx, ev in enumerate(events)]
    if norm_chunk is None and not norm_offsets:
        return validated_events

    out: list[tuple[str, dict[str, Any]]] = []
    i = 0
    n = len(validated_events)
    while i < n:
        ev_type, ev_payload = validated_events[i]
        is_tool, block_idx, first_inp = _is_tool_input_delta(ev_type, ev_payload)
        if not is_tool:
            out.append((ev_type, ev_payload))
            i += 1
            continue

        # Coalesce contiguous toolUse.input deltas belonging to the same integer contentBlockIndex
        parts = [first_inp]
        template_payload = ev_payload
        j = i + 1
        if block_idx is not None:
            while j < n:
                nxt_type, nxt_payload = validated_events[j]
                nxt_is_tool, nxt_idx, nxt_inp = _is_tool_input_delta(nxt_type, nxt_payload)
                if not nxt_is_tool or nxt_idx is None or nxt_idx != block_idx:
                    break
                parts.append(nxt_inp)
                j += 1

        full_input = "".join(parts)
        pieces = _slice_tool_input(
            full_input,
            chunk_size=norm_chunk,
            split_offsets=norm_offsets,
        )
        if len(out) + len(pieces) > MAX_RECHUNK_EVENTS:
            raise ValueError(
                f"Re-chunked stream exceeds maximum of {MAX_RECHUNK_EVENTS} events."
            )
        base_delta = template_payload["delta"]
        base_tool_use = base_delta["toolUse"]
        has_extra_keys = any(k not in ("contentBlockIndex", "delta") for k in template_payload)
        for piece in pieces:
            if has_extra_keys:
                new_payload = copy.deepcopy(template_payload)
                new_payload["delta"]["toolUse"]["input"] = piece
            else:
                new_tool_use = dict(base_tool_use)
                new_tool_use["input"] = piece
                new_delta = dict(base_delta)
                new_delta["toolUse"] = new_tool_use
                new_payload = dict(template_payload)
                new_payload["delta"] = new_delta
            out.append(("contentBlockDelta", new_payload))
        i = j

    return out
