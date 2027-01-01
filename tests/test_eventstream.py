"""Tests for AWS binary event-stream framing, CRC32 verification, and botocore parity."""

from __future__ import annotations

import unittest

from converse_local.eventstream import (
    EventStreamChecksumError,
    EventStreamError,
    decode_frames,
    encode_event,
    encode_exception,
)


class TestEventStreamCodec(unittest.TestCase):
    def test_roundtrip_multiple_events_and_exception(self) -> None:
        buf = b"".join(
            [
                encode_event("messageStart", {"role": "assistant"}),
                encode_event(
                    "contentBlockDelta",
                    {"contentBlockIndex": 0, "delta": {"text": "Привет, Bedrock!"}},
                ),
                encode_exception("throttlingException", "Rate exceeded mid-stream"),
            ]
        )
        frames = decode_frames(buf)
        self.assertEqual(len(frames), 3)

        self.assertEqual(frames[0].message_type, "event")
        self.assertEqual(frames[0].event_type, "messageStart")
        self.assertEqual(frames[0].json(), {"role": "assistant"})

        self.assertEqual(frames[1].event_type, "contentBlockDelta")
        self.assertEqual(frames[1].json()["delta"]["text"], "Привет, Bedrock!")

        self.assertEqual(frames[2].message_type, "exception")
        self.assertEqual(frames[2].exception_type, "throttlingException")
        self.assertEqual(frames[2].json(), {"message": "Rate exceeded mid-stream"})

    def test_prelude_crc_corruption_raises(self) -> None:
        raw = bytearray(encode_event("messageStart", {"role": "assistant"}))
        raw[10] ^= 0xFF  # Corrupt prelude CRC
        with self.assertRaises(EventStreamChecksumError):
            decode_frames(bytes(raw))

    def test_message_crc_corruption_raises(self) -> None:
        raw = bytearray(encode_event("messageStart", {"role": "assistant"}))
        raw[-1] ^= 0xFF  # Corrupt trailing message CRC
        with self.assertRaises(EventStreamChecksumError):
            decode_frames(bytes(raw))

    def test_truncated_buffer_raises(self) -> None:
        raw = encode_event("messageStart", {"role": "assistant"})
        with self.assertRaises(EventStreamError):
            decode_frames(raw[:-3])

    def test_botocore_eventstream_buffer_parity(self) -> None:
        try:
            from botocore.eventstream import EventStreamBuffer
        except ImportError:
            self.skipTest("botocore not installed in this environment")

        raw = b"".join(
            [
                encode_event("messageStart", {"role": "assistant"}),
                encode_exception("throttlingException", "Simulated AWS camelCase mid-stream error"),
            ]
        )
        es_buf = EventStreamBuffer()
        es_buf.add_data(raw)
        parsed = list(es_buf)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0].headers[":event-type"], "messageStart")
        self.assertEqual(parsed[1].headers[":message-type"], "exception")
        self.assertEqual(parsed[1].headers[":exception-type"], "throttlingException")


if __name__ == "__main__":
    unittest.main()
