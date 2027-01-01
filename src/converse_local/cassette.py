"""Deterministic secret-scrubbed JSONL cassette store for CI record/replay."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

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
    "auth",
    "bearer",
    "cookie",
    "session",
    "csrf",
    "password",
    "credential",
)

_REQUIRED_ENTRY_KEYS = ("fingerprint", "endpoint", "model_id", "request", "response")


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
                diffs.append(f"{sub_path}: unexpected key in actual ({actual[key]!r})")
            elif key not in actual:
                diffs.append(f"{sub_path}: missing key in actual (expected {expected[key]!r})")
            else:
                diffs.extend(json_pointer_diff(expected[key], actual[key], sub_path))
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            diffs.append(f"{path or '/'}: list length {len(expected)} != {len(actual)}")
        for idx in range(min(len(expected), len(actual))):
            diffs.extend(json_pointer_diff(expected[idx], actual[idx], f"{path}/{idx}"))
    elif expected != actual:
        diffs.append(f"{path or '/'}: {expected!r} != {actual!r}")

    return diffs


def _parse_jsonl_entries(path: Path) -> dict[str, CassetteEntry]:
    entries: dict[str, CassetteEntry] = {}
    if not path.exists():
        return entries
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CassetteCorruptError(
                f"Corrupt cassette JSONL in {path} line {line_no}: {exc.msg}"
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
        entry = CassetteEntry(
            fingerprint=raw["fingerprint"],
            endpoint=raw["endpoint"],
            model_id=raw["model_id"],
            request=raw["request"],
            response=raw["response"],
        )
        entries[entry.fingerprint] = entry
    return entries


def _best_effort_chmod_0600(path: Path | str) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class CassetteStore:
    """Thread-safe JSONL cassette store with deduplication and field-level miss diffs."""

    def __init__(self, cassette_dir: Path) -> None:
        self.cassette_dir = Path(cassette_dir)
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
        )

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        if fcntl is None:
            yield
            return
        lock_path = self.cassette_dir / "converse_cassettes.jsonl.lock"
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | nofollow, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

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
        with self._lock:
            existing = self._entries.get(fp)
            if existing is not None and existing.response == response:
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
                    self._entries = merged

                    lines = [self._serialize_entry(e) for e in self._entries.values()]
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
                        os.replace(tmp_path, self.cassette_file)
                    except BaseException:
                        if tmp_path is not None:
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
                        raise
                else:
                    self._entries[fp] = entry
                    flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | nofollow
                    fd = os.open(self.cassette_file, flags, 0o600)
                    with os.fdopen(fd, "a", encoding="utf-8") as fh:
                        fh.write(self._serialize_entry(entry) + "\n")
                    _best_effort_chmod_0600(self.cassette_file)
        return entry
