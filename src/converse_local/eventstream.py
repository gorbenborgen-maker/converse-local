"""Pure-stdlib AWS binary event-stream (application/vnd.amazon.eventstream) codec.

Wire format (all multi-byte integers are big-endian unsigned):
  Prelude (12 bytes):
    - total_byte_length (uint32)
    - headers_byte_length (uint32)
    - prelude_crc (uint32, IEEE CRC32 of the first 8 bytes)
  Headers (headers_byte_length bytes):
    - Repeated:
      - name_len (uint8)
      - name (UTF-8 bytes)
      - value_type (uint8; 7 = UTF-8 string)
      - value_len (uint16)
      - value (UTF-8 bytes)
  Payload (variable bytes)
  Message CRC (4 bytes, IEEE CRC32 of prelude + headers + payload)
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from typing import Any

CONTENT_TYPE_EVENTSTREAM = "application/vnd.amazon.eventstream"
HEADER_TYPE_STRING = 7
MIN_FRAME_LEN = 16  # 12-byte prelude + 4-byte message CRC
MAX_HEADERS_LEN = 128 * 1024  # 128 KiB AWS EventStream headers limit
MAX_FRAME_LEN = 16 * 1024 * 1024  # 16 MiB AWS EventStream frame limit
MAX_DECODE_FRAMES = 100_000


class EventStreamError(ValueError):
    """Raised when an AWS event-stream frame cannot be encoded or decoded."""


class EventStreamChecksumError(EventStreamError):
    """Raised when prelude_crc or message_crc verification fails."""


@dataclass(frozen=True)
class EventStreamFrame:
    """Decoded AWS binary event-stream frame."""

    headers: dict[str, str]
    payload: bytes

    @property
    def message_type(self) -> str | None:
        return self.headers.get(":message-type")

    @property
    def event_type(self) -> str | None:
        return self.headers.get(":event-type")

    @property
    def exception_type(self) -> str | None:
        return self.headers.get(":exception-type")

    def json(self) -> Any:
        if not self.payload:
            return {}
        return json.loads(self.payload.decode("utf-8"))


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def encode_headers(headers: dict[str, str]) -> bytes:
    """Encode string headers according to the AWS EventStream binary spec."""
    parts: list[bytes] = []
    total_len = 0
    for name, value in headers.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise EventStreamError(
                f"Header names and values must be strings, got ({type(name).__name__}, {type(value).__name__})."
            )
        name_bytes = name.encode("utf-8")
        value_bytes = value.encode("utf-8")
        if len(name_bytes) == 0:
            raise EventStreamError("Header name cannot be empty.")
        if len(name_bytes) > 255:
            raise EventStreamError(f"Header name too long ({len(name_bytes)} bytes): {name!r}")
        if len(value_bytes) > 65535:
            raise EventStreamError(f"Header value too long ({len(value_bytes)} bytes) for {name!r}")
        entry_len = 1 + len(name_bytes) + 3 + len(value_bytes)
        total_len += entry_len
        if total_len > MAX_HEADERS_LEN:
            raise EventStreamError(
                f"Encoded headers length {total_len} exceeds maximum of {MAX_HEADERS_LEN} bytes."
            )
        parts.append(struct.pack("!B", len(name_bytes)))
        parts.append(name_bytes)
        parts.append(struct.pack("!BH", HEADER_TYPE_STRING, len(value_bytes)))
        parts.append(value_bytes)
    return b"".join(parts)


def encode_frame(headers: dict[str, str], payload: bytes) -> bytes:
    """Encode a single AWS binary event-stream frame with prelude and message CRCs."""
    if not isinstance(payload, (bytes, bytearray)):
        raise EventStreamError(f"Payload must be bytes, got {type(payload).__name__}.")
    headers_bytes = encode_headers(headers)
    total_len = 12 + len(headers_bytes) + len(payload) + 4
    if total_len > MAX_FRAME_LEN:
        raise EventStreamError(f"Frame total_len={total_len} exceeds uint32 maximum ({MAX_FRAME_LEN}).")
    prelude_without_crc = struct.pack("!II", total_len, len(headers_bytes))
    prelude_crc = _crc32(prelude_without_crc)
    prelude = prelude_without_crc + struct.pack("!I", prelude_crc)
    body = prelude + headers_bytes + bytes(payload)
    message_crc = _crc32(body)
    return body + struct.pack("!I", message_crc)


def encode_event(event_type: str, payload: dict[str, Any]) -> bytes:
    """Encode a normal Bedrock ConverseStream event frame."""
    payload_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    headers = {
        ":event-type": event_type,
        ":content-type": "application/json",
        ":message-type": "event",
    }
    return encode_frame(headers, payload_bytes)


def encode_exception(exception_type: str, message: str) -> bytes:
    """Encode a mid-stream Bedrock exception frame (e.g. camelCase throttlingException)."""
    payload_bytes = json.dumps({"message": message}, separators=(",", ":")).encode("utf-8")
    headers = {
        ":exception-type": exception_type,
        ":content-type": "application/json",
        ":message-type": "exception",
    }
    return encode_frame(headers, payload_bytes)


def decode_frames(data: bytes, *, max_frames: int = MAX_DECODE_FRAMES) -> list[EventStreamFrame]:
    """Decode one or more concatenated AWS binary event-stream frames with CRC verification."""
    frames: list[EventStreamFrame] = []
    offset = 0
    length = len(data)

    while offset < length:
        if len(frames) >= max_frames:
            raise EventStreamError(f"Frame count exceeds maximum of {max_frames}")
        if length - offset < MIN_FRAME_LEN:
            raise EventStreamError(f"Truncated frame at offset {offset}: {length - offset} bytes left")

        total_len, headers_len, expected_prelude_crc = struct.unpack_from("!III", data, offset)
        if total_len < MIN_FRAME_LEN or offset + total_len > length:
            raise EventStreamError(
                f"Invalid total_len={total_len} at offset {offset} (buffer len={length})"
            )

        actual_prelude_crc = _crc32(data[offset : offset + 8])
        if actual_prelude_crc != expected_prelude_crc:
            raise EventStreamChecksumError(
                f"Prelude CRC mismatch at offset {offset}: "
                f"expected {expected_prelude_crc:#010x}, got {actual_prelude_crc:#010x}"
            )

        if headers_len > MAX_HEADERS_LEN:
            raise EventStreamError(
                f"headers_len={headers_len} exceeds maximum of {MAX_HEADERS_LEN} bytes."
            )
        frame_end = offset + total_len
        headers_start = offset + 12
        headers_end = headers_start + headers_len
        if headers_end > frame_end - 4:
            raise EventStreamError(f"headers_len={headers_len} exceeds frame payload boundary")

        expected_msg_crc = struct.unpack_from("!I", data, frame_end - 4)[0]
        actual_msg_crc = _crc32(data[offset : frame_end - 4])
        if actual_msg_crc != expected_msg_crc:
            raise EventStreamChecksumError(
                f"Message CRC mismatch at offset {offset}: "
                f"expected {expected_msg_crc:#010x}, got {actual_msg_crc:#010x}"
            )

        headers: dict[str, str] = {}
        pos = headers_start
        while pos < headers_end:
            name_len = data[pos]
            pos += 1
            if name_len == 0:
                raise EventStreamError("Header name cannot be empty.")
            if pos + name_len > headers_end:
                raise EventStreamError(
                    f"Truncated header name (need {name_len} bytes, {headers_end - pos} left)"
                )
            try:
                name = data[pos : pos + name_len].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise EventStreamError(f"Invalid UTF-8 in header name: {exc}") from exc
            pos += name_len

            if pos + 1 > headers_end:
                raise EventStreamError(f"Truncated header value_type for {name!r}")
            value_type = data[pos]
            pos += 1
            if value_type != HEADER_TYPE_STRING:
                raise EventStreamError(f"Unsupported header value_type={value_type} for {name!r}")

            if pos + 2 > headers_end:
                raise EventStreamError(f"Truncated header value_len for {name!r}")
            value_len = struct.unpack_from("!H", data, pos)[0]
            pos += 2

            if pos + value_len > headers_end:
                raise EventStreamError(
                    f"Truncated header value for {name!r} "
                    f"(need {value_len} bytes, {headers_end - pos} left)"
                )
            try:
                value = data[pos : pos + value_len].decode("utf-8")
            except UnicodeDecodeError as exc:
                raise EventStreamError(f"Invalid UTF-8 in header value for {name!r}: {exc}") from exc
            pos += value_len
            if name in headers:
                raise EventStreamError(f"Duplicate header name {name!r} in event-stream frame.")
            headers[name] = value

        payload = data[headers_end : frame_end - 4]
        frames.append(EventStreamFrame(headers=headers, payload=payload))
        offset = frame_end

    return frames
