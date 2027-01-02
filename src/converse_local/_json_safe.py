"""Deterministic depth-bounded JSON loader (Python 3.10-3.14+ safe)."""

from __future__ import annotations

import json
from typing import Any

MAX_JSON_DEPTH = 128


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def check_json_depth(text: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    """Verify JSON container nesting depth does not exceed ``max_depth``."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum of {max_depth}.")
        elif ch == "}" or ch == "]":
            if depth > 0:
                depth -= 1


def safe_json_loads(text: str, *, max_depth: int = MAX_JSON_DEPTH) -> Any:
    """Parse JSON with strict constant rejection and deterministic nesting depth limit."""
    check_json_depth(text, max_depth=max_depth)
    return json.loads(text, parse_constant=_reject_json_constant)
