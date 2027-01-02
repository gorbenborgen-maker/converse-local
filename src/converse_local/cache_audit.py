"""Thread-safe multi-turn Bedrock prompt-cache simulator and prefix-drift auditor."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

_DYNAMIC_LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("iso_timestamp", re.compile(r"\b20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")),
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
]

_MAX_MODELS = 256
_MAX_HASHES_PER_MODEL = 1024
_MAX_WARNINGS = 500


@dataclass
class CacheTurnOutcome:
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    hit: bool = False
    warnings: list[str] = field(default_factory=list)


def _estimate_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return max(1, len(text) // 4) if text else 0


def _extract_prefix_before_cache_point(payload: dict[str, Any]) -> tuple[list[Any], int]:
    """Extract ordered Bedrock prefix (tools -> system -> messages) up to the last cachePoint.

    Returns (prefix_items, cache_point_count).
    """
    prefix: list[Any] = []
    cache_points = 0
    last_cp_len = 0

    tool_cfg = payload.get("toolConfig")
    if isinstance(tool_cfg, dict):
        tools_list = tool_cfg.get("tools")
        for item in tools_list if isinstance(tools_list, list) else []:
            if isinstance(item, dict) and "cachePoint" in item:
                cache_points += 1
                last_cp_len = len(prefix)
            else:
                prefix.append(("tool", item))

    system_list = payload.get("system")
    for block in system_list if isinstance(system_list, list) else []:
        if isinstance(block, dict) and "cachePoint" in block:
            cache_points += 1
            last_cp_len = len(prefix)
        else:
            prefix.append(("system", block))

    messages_list = payload.get("messages")
    for msg in messages_list if isinstance(messages_list, list) else []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content_list = msg.get("content")
        for block in content_list if isinstance(content_list, list) else []:
            if isinstance(block, dict) and "cachePoint" in block:
                cache_points += 1
                last_cp_len = len(prefix)
            else:
                prefix.append((f"msg:{role}", block))

    return prefix[:last_cp_len], cache_points


class CacheAuditor:
    """Tracks multi-turn Bedrock prompt-cache hits, misses, and prefix drift with bounded LRU state."""

    def __init__(
        self,
        *,
        max_models: int = _MAX_MODELS,
        max_hashes_per_model: int = _MAX_HASHES_PER_MODEL,
        max_warnings: int = _MAX_WARNINGS,
    ) -> None:
        self._lock = threading.Lock()
        self._max_models = max(1, int(max_models))
        self._max_hashes_per_model = max(1, int(max_hashes_per_model))
        self._seen_prefixes: OrderedDict[str, OrderedDict[str, None]] = OrderedDict()
        self._last_prefix_text: OrderedDict[str, str] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._total_read_tokens = 0
        self._total_write_tokens = 0
        self._warnings: deque[str] = deque(maxlen=max(1, int(max_warnings)))

    def evaluate(self, model_id: str, payload: dict[str, Any]) -> CacheTurnOutcome:
        decoded_model = unquote(model_id)
        prefix_items, cache_points = _extract_prefix_before_cache_point(payload)
        if cache_points == 0 or not prefix_items:
            return CacheTurnOutcome()

        # Preserve exact serialization order (tool reordering busts real Bedrock caches!)
        serialized = json.dumps(prefix_items, separators=(",", ":"), ensure_ascii=False)
        prefix_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
        prefix_tokens = _estimate_tokens(serialized)

        warnings: list[str] = []
        for leak_name, regex in _DYNAMIC_LEAK_PATTERNS:
            if regex.search(serialized):
                warnings.append(
                    f"Dynamic {leak_name} detected before cachePoint for {decoded_model!r}; "
                    "this invalidates Bedrock prompt caching across turns."
                )

        with self._lock:
            model_seen = self._seen_prefixes.get(decoded_model)
            if model_seen is None:
                model_seen = OrderedDict()
                self._seen_prefixes[decoded_model] = model_seen
                while len(self._seen_prefixes) > self._max_models:
                    evicted_model, _ = self._seen_prefixes.popitem(last=False)
                    self._last_prefix_text.pop(evicted_model, None)
            else:
                self._seen_prefixes.move_to_end(decoded_model)

            if prefix_hash in model_seen:
                model_seen.move_to_end(prefix_hash)
                self._hits += 1
                self._total_read_tokens += prefix_tokens
                if warnings:
                    self._warnings.extend(warnings)
                return CacheTurnOutcome(
                    cache_read_tokens=prefix_tokens,
                    cache_write_tokens=0,
                    hit=True,
                    warnings=warnings,
                )

            if model_seen and decoded_model in self._last_prefix_text:
                warnings.append(
                    f"Prefix drift on {decoded_model!r}: cachePoint prefix changed since prior turn "
                    f"(~{prefix_tokens} tokens rewritten at cold-write rate)."
                )

            model_seen[prefix_hash] = None
            while len(model_seen) > self._max_hashes_per_model:
                model_seen.popitem(last=False)

            self._last_prefix_text[decoded_model] = serialized
            self._last_prefix_text.move_to_end(decoded_model)
            while len(self._last_prefix_text) > self._max_models:
                self._last_prefix_text.popitem(last=False)

            self._misses += 1
            self._total_write_tokens += prefix_tokens
            if warnings:
                self._warnings.extend(warnings)

            return CacheTurnOutcome(
                cache_read_tokens=0,
                cache_write_tokens=prefix_tokens,
                hit=False,
                warnings=warnings,
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
                "cache_read_tokens": self._total_read_tokens,
                "cache_write_tokens": self._total_write_tokens,
                "warnings": list(self._warnings),
            }

    def reset(self) -> None:
        with self._lock:
            self._seen_prefixes.clear()
            self._last_prefix_text.clear()
            self._hits = 0
            self._misses = 0
            self._total_read_tokens = 0
            self._total_write_tokens = 0
            self._warnings.clear()
