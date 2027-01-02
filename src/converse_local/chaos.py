"""Chaos / fault injection helpers for AWS Bedrock Converse & ConverseStream."""

from __future__ import annotations

import threading
from dataclasses import replace

from starlette.responses import JSONResponse

from .config import ChaosRule, ErrorCasing

# Default HTTP status codes matching AWS Bedrock Runtime REST error mapping
DEFAULT_HTTP_STATUS: dict[str, int] = {
    "throttlingexception": 429,
    "serviceunavailableexception": 503,
    "modeltimeoutexception": 408,
    "validationexception": 400,
    "accessdeniedexception": 403,
    "resourcenotfoundexception": 404,
    "internalserverexception": 500,
    "modelerrorexception": 424,
    "modelstreamerrorexception": 424,
}

CANONICAL_PASCAL: dict[str, str] = {
    "throttlingexception": "ThrottlingException",
    "serviceunavailableexception": "ServiceUnavailableException",
    "modeltimeoutexception": "ModelTimeoutException",
    "validationexception": "ValidationException",
    "accessdeniedexception": "AccessDeniedException",
    "resourcenotfoundexception": "ResourceNotFoundException",
    "internalserverexception": "InternalServerException",
    "modelerrorexception": "ModelErrorException",
    "modelstreamerrorexception": "ModelStreamErrorException",
}


def format_error_type(error_type: str, casing: ErrorCasing) -> str:
    """Format Bedrock exception name as camelCase (mid-stream AWS quirk) or PascalCase."""
    clean = error_type.strip()
    pascal = CANONICAL_PASCAL.get(clean.lower(), clean)
    if casing == "camel" and pascal:
        return pascal[0].lower() + pascal[1:]
    if casing == "pascal" and pascal:
        return pascal[0].upper() + pascal[1:]
    return pascal


def make_http_error_response(
    error_type: str,
    message: str,
    status_code: int | None = None,
) -> JSONResponse:
    """Return an AWS-formatted JSON error response with x-amzn-errortype header."""
    if any(ch in error_type for ch in ("\r", "\n", "\x00")):
        raise ValueError("error_type must not contain CR, LF, or NUL control characters.")
    pascal_type = format_error_type(error_type, "pascal")
    code = status_code or DEFAULT_HTTP_STATUS.get(pascal_type.lower(), 500)
    return JSONResponse(
        status_code=code,
        content={"message": message},
        headers={"x-amzn-errortype": pascal_type},
    )


MAX_LATENCY_MS = 60_000


def parse_inject_spec(spec: str, default_casing: ErrorCasing = "camel") -> ChaosRule:
    """Parse CLI fault spec into a ChaosRule.

    Supported formats:
      - "throttlingException"                    -> HTTP 429 before response
      - "throttlingException:after=3"            -> mid-stream exception after 3 delta chunks
      - "serviceUnavailableException:after=2"    -> mid-stream exception after 2 delta chunks
      - "throttlingException:after=3:hits=1"     -> trigger once, then succeed (for retry tests!)
      - "http429" or "http429:hits=1"            -> shorthand for ThrottlingException HTTP 429
    """
    raw = spec.strip()
    if not raw:
        raise ValueError("Inject spec cannot be empty.")

    parts = raw.split(":")
    error_type = parts[0].strip()
    if not error_type:
        raise ValueError(f"Inject spec {spec!r} is missing an error type.")

    http_status: int | None = None
    if error_type.lower() == "http429":
        error_type = "ThrottlingException"
        http_status = 429

    after_chunks: int | None = None
    remaining_hits: int | None = None
    latency_ms = 0

    for part in parts[1:]:
        seg = part.strip()
        if not seg or "=" not in seg:
            raise ValueError(
                f"Invalid inject spec segment {part!r} in {spec!r}; expected key=value."
            )
        k, v = seg.split("=", 1)
        k = k.strip().lower()
        v = v.strip()
        if k in ("after", "after_chunks", "after-chunks"):
            try:
                after_chunks = int(v)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for after_chunks: {v!r}.") from exc
            if after_chunks < 0:
                raise ValueError(f"after_chunks must be >= 0, got {after_chunks}.")
        elif k in ("hits", "count", "times"):
            try:
                remaining_hits = int(v)
            except ValueError as exc:
                raise ValueError(f"Invalid integer for remaining_hits: {v!r}.") from exc
            if remaining_hits < 1:
                raise ValueError(f"remaining_hits must be >= 1, got {remaining_hits}.")
        elif k in ("latency", "latency_ms"):
            try:
                latency_ms = int(v.removesuffix("ms"))
            except ValueError as exc:
                raise ValueError(f"Invalid integer for latency_ms: {v!r}.") from exc
            if latency_ms < 0 or latency_ms > MAX_LATENCY_MS:
                raise ValueError(
                    f"latency_ms must be between 0 and {MAX_LATENCY_MS}, got {latency_ms}."
                )
        elif k == "casing":
            v_low = v.lower()
            if v_low not in ("camel", "pascal"):
                raise ValueError(f"casing must be 'camel' or 'pascal', got {v!r}.")
            default_casing = v_low  # type: ignore[assignment]
        else:
            raise ValueError(f"Unknown inject spec key {k!r} in {spec!r}.")

    return ChaosRule(
        error_type=error_type,
        after_chunks=after_chunks,
        http_status=http_status,
        latency_ms=latency_ms,
        casing=default_casing,
        remaining_hits=remaining_hits,
    )


class ChaosController:
    """Thread-safe mutable fault queue attached to app.state for CLI and pytest injection."""

    def __init__(self, initial_rules: list[ChaosRule] | None = None) -> None:
        self._lock = threading.Lock()
        self._rules: list[ChaosRule] = list(initial_rules or [])

    def add(self, rule: ChaosRule) -> None:
        with self._lock:
            self._rules.append(rule)

    def clear(self) -> None:
        with self._lock:
            self._rules.clear()

    def next_pre_response_error(self) -> ChaosRule | None:
        """Consume and return a copy of the first active pre-stream HTTP error rule."""
        with self._lock:
            idx = 0
            while idx < len(self._rules):
                rule = self._rules[idx]
                if rule.after_chunks is None:
                    if rule.remaining_hits is not None and rule.remaining_hits <= 0:
                        self._rules.pop(idx)
                        continue
                    return self._consume_locked(idx)
                idx += 1
            return None

    def next_mid_stream_error(self) -> ChaosRule | None:
        """Consume and return a copy of the first active mid-stream exception rule."""
        with self._lock:
            idx = 0
            while idx < len(self._rules):
                rule = self._rules[idx]
                if rule.after_chunks is not None:
                    if rule.remaining_hits is not None and rule.remaining_hits <= 0:
                        self._rules.pop(idx)
                        continue
                    return self._consume_locked(idx)
                idx += 1
            return None

    def _consume_locked(self, idx: int) -> ChaosRule:
        rule = self._rules[idx]
        snapshot = replace(rule)
        if rule.remaining_hits is not None:
            rule.remaining_hits -= 1
            if rule.remaining_hits <= 0:
                self._rules.pop(idx)
        return snapshot
