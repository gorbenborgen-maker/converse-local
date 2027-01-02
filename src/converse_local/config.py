"""Configuration dataclasses and TOML loader for converse-local."""

from __future__ import annotations

import fnmatch
import math
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

from .cassette import validate_replay_boundaries
from .guardrails import GuardrailPolicy

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


ErrorCasing = Literal["camel", "pascal"]
CassetteMode = Literal["off", "record", "replay", "auto"]
RouteMode = Literal["bridge", "mock"]

_VALID_ERROR_CASINGS: tuple[str, ...] = ("camel", "pascal")
_VALID_CASSETTE_MODES: tuple[str, ...] = ("off", "record", "replay", "auto")
_VALID_ROUTE_MODES: tuple[str, ...] = ("bridge", "mock")

_ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "host",
        "port",
        "strict_aws",
        "error_casing",
        "cassette_dir",
        "cassette_mode",
        "replay_chunk_size",
        "replay_split_offsets",
        "timeout_seconds",
        "max_captured_requests",
        "routes",
        "guardrail",
    }
)
_ALLOWED_ROUTE_KEYS = frozenset(
    {
        "model_pattern",
        "mode",
        "upstream_url",
        "upstream_api_key",
        "upstream_model",
        "mock_reply",
        "mock_tool_calls",
        "mock_reasoning",
        "mock_redacted_reasoning",
    }
)
_ALLOWED_GUARDRAIL_KEYS = frozenset(
    {
        "blocked_terms",
        "blocked_patterns",
        "block_pii",
        "blocked_message",
    }
)


@dataclass
class ChaosRule:
    """Fault injection rule for Converse or ConverseStream."""

    error_type: str  # e.g. throttlingException, serviceUnavailableException, validationException
    after_chunks: int | None = None  # None -> HTTP error before streaming; >=0 -> mid-stream event
    http_status: int | None = None
    message: str | None = None
    latency_ms: int = 0
    casing: ErrorCasing = "camel"
    remaining_hits: int | None = None  # None -> always trigger; int -> trigger N times then expire


@dataclass
class RouteConfig:
    """Routing rule matching a Bedrock modelId or ARN."""

    model_pattern: str = "*"
    mode: RouteMode = "mock"
    upstream_url: str | None = None
    upstream_api_key: str | None = field(default=None, repr=False)
    upstream_model: str | None = None
    mock_reply: str = "Hello from converse-local."
    mock_tool_calls: list[dict[str, object]] = field(default_factory=list)
    mock_reasoning: str | None = None
    mock_redacted_reasoning: bool = False

    def matches(self, model_id: str) -> bool:
        decoded = unquote(model_id)
        return fnmatch.fnmatch(decoded, self.model_pattern) or fnmatch.fnmatch(
            model_id, self.model_pattern
        )


@dataclass
class ServerConfig:
    """Top-level configuration for converse-local server."""

    host: str = "127.0.0.1"
    port: int = 8788
    strict_aws: bool = False
    error_casing: ErrorCasing = "camel"
    cassette_dir: Path | None = None
    cassette_mode: CassetteMode = "off"
    replay_chunk_size: int | None = None
    replay_split_offsets: tuple[int, ...] = ()
    timeout_seconds: float = 120.0
    max_captured_requests: int = 1000
    routes: list[RouteConfig] = field(default_factory=lambda: [RouteConfig()])
    chaos_rules: list[ChaosRule] = field(default_factory=list)
    guardrail_policy: GuardrailPolicy = field(default_factory=GuardrailPolicy)
    _boundaries_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    def get_replay_boundaries(self) -> tuple[int | None, tuple[int, ...]]:
        """Atomically read (replay_chunk_size, replay_split_offsets)."""
        with self._boundaries_lock:
            return self.replay_chunk_size, self.replay_split_offsets

    def set_replay_boundaries(
        self,
        *,
        chunk_size: int | None = None,
        split_offsets: tuple[int, ...] | list[int] | None = (),
    ) -> tuple[int | None, tuple[int, ...]]:
        """Validate and atomically update replay boundary settings."""
        norm_chunk, norm_offsets = validate_replay_boundaries(
            chunk_size=chunk_size,
            split_offsets=split_offsets,
        )
        with self._boundaries_lock:
            self.replay_chunk_size = norm_chunk
            self.replay_split_offsets = norm_offsets
        return norm_chunk, norm_offsets

    def resolve_route(self, model_id: str) -> RouteConfig:
        for route in self.routes:
            if route.matches(model_id):
                return route
        return RouteConfig()


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Invalid {name} {val!r}; expected boolean.")
    return val


def _require_int(val: Any, name: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"Invalid {name} {val!r}; expected integer.")
    return val


def _require_str(val: Any, name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(val, str) or (not allow_empty and not val.strip()):
        raise ValueError(
            f"Invalid {name} {val!r}; expected {'string' if allow_empty else 'non-empty string'}."
        )
    return val


def _validate_api_key(val: str | None, name: str) -> str | None:
    if val is not None and any(ch in val for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Invalid {name}; must not contain CR, LF, or NUL control characters.")
    return val


def _require_opt_str(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"Invalid {name} {val!r}; expected string.")
    return val


def _require_str_list(val: Any, name: str) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"Invalid {name}; expected list of strings.")
    return list(val)


def _reject_unknown_keys(mapping: dict[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration key(s) in {context}: {', '.join(unknown)}.")


def load_config(path: str | Path) -> ServerConfig:
    """Load and validate ServerConfig from a TOML file."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    _reject_unknown_keys(raw, _ALLOWED_TOP_LEVEL_KEYS, "top-level config")

    host = _require_str(raw.get("host", "127.0.0.1"), "host", allow_empty=False)

    error_casing = raw.get("error_casing", "camel")
    if not isinstance(error_casing, str) or error_casing not in _VALID_ERROR_CASINGS:
        raise ValueError(
            f"Invalid error_casing {error_casing!r}; expected one of {_VALID_ERROR_CASINGS}."
        )

    cassette_mode = raw.get("cassette_mode", "off")
    if not isinstance(cassette_mode, str) or cassette_mode not in _VALID_CASSETTE_MODES:
        raise ValueError(
            f"Invalid cassette_mode {cassette_mode!r}; expected one of {_VALID_CASSETTE_MODES}."
        )

    strict_aws = _require_bool(raw.get("strict_aws", False), "strict_aws")

    port = _require_int(raw.get("port", 8788), "port")
    if not (0 <= port <= 65535):
        raise ValueError(f"Invalid port {port}; expected 0..65535.")

    timeout_raw = raw.get("timeout_seconds", 120.0)
    if not isinstance(timeout_raw, (int, float)) or isinstance(timeout_raw, bool):
        raise ValueError(f"Invalid timeout_seconds {timeout_raw!r}; expected positive number.")
    timeout_seconds = float(timeout_raw)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or timeout_seconds > 3600.0:
        raise ValueError(
            f"Invalid timeout_seconds {timeout_seconds}; must be finite and in (0, 3600]."
        )

    max_captured_requests = _require_int(
        raw.get("max_captured_requests", 1000), "max_captured_requests"
    )
    if max_captured_requests < 0:
        raise ValueError(
            f"Invalid max_captured_requests {max_captured_requests}; must be >= 0."
        )

    raw_routes = raw.get("routes", [])
    if not isinstance(raw_routes, list):
        raise ValueError("Invalid routes; expected array of tables.")
    routes: list[RouteConfig] = []
    for idx, r in enumerate(raw_routes):
        if not isinstance(r, dict):
            raise ValueError(f"Invalid routes[{idx}]; expected table.")
        _reject_unknown_keys(r, _ALLOWED_ROUTE_KEYS, f"routes[{idx}]")
        route_mode = r.get("mode", "mock")
        if not isinstance(route_mode, str) or route_mode not in _VALID_ROUTE_MODES:
            raise ValueError(
                f"Invalid routes[{idx}].mode {route_mode!r}; expected one of {_VALID_ROUTE_MODES}."
            )
        mock_tool_calls = r.get("mock_tool_calls", [])
        if not isinstance(mock_tool_calls, list) or not all(
            isinstance(tc, dict) for tc in mock_tool_calls
        ):
            raise ValueError(f"Invalid routes[{idx}].mock_tool_calls; expected list of tables.")
        upstream_url = _require_opt_str(r.get("upstream_url"), f"routes[{idx}].upstream_url")
        if route_mode == "bridge" and (not isinstance(upstream_url, str) or not upstream_url.strip()):
            raise ValueError(
                f"Invalid routes[{idx}].upstream_url; required non-empty string when mode='bridge'."
            )
        routes.append(
            RouteConfig(
                model_pattern=_require_str(
                    r.get("model_pattern", "*"), f"routes[{idx}].model_pattern", allow_empty=False
                ),
                mode=route_mode,
                upstream_url=upstream_url,
                upstream_api_key=_validate_api_key(
                    _require_opt_str(
                        r.get("upstream_api_key"), f"routes[{idx}].upstream_api_key"
                    ),
                    f"routes[{idx}].upstream_api_key",
                ),
                upstream_model=_require_opt_str(
                    r.get("upstream_model"), f"routes[{idx}].upstream_model"
                ),
                mock_reply=_require_str(
                    r.get("mock_reply", "Hello from converse-local."), f"routes[{idx}].mock_reply"
                ),
                mock_tool_calls=list(mock_tool_calls),
                mock_reasoning=_require_opt_str(
                    r.get("mock_reasoning"), f"routes[{idx}].mock_reasoning"
                ),
                mock_redacted_reasoning=_require_bool(
                    r.get("mock_redacted_reasoning", False),
                    f"routes[{idx}].mock_redacted_reasoning",
                ),
            )
        )
    if not routes:
        routes = [RouteConfig()]

    gr = raw.get("guardrail", {})
    if not isinstance(gr, dict):
        raise ValueError("Invalid guardrail; expected table.")
    _reject_unknown_keys(gr, _ALLOWED_GUARDRAIL_KEYS, "guardrail")
    blocked_terms = _require_str_list(gr.get("blocked_terms", []), "guardrail.blocked_terms")
    blocked_patterns = _require_str_list(
        gr.get("blocked_patterns", []), "guardrail.blocked_patterns"
    )
    if len(blocked_terms) > 500:
        raise ValueError("Invalid guardrail.blocked_terms; maximum 500 entries allowed.")
    if len(blocked_patterns) > 500:
        raise ValueError("Invalid guardrail.blocked_patterns; maximum 500 entries allowed.")
    guardrail_policy = GuardrailPolicy(
        blocked_terms=blocked_terms,
        blocked_patterns=blocked_patterns,
        block_pii=_require_bool(gr.get("block_pii", False), "guardrail.block_pii"),
        blocked_message=_require_str(
            gr.get("blocked_message", "Sorry, the model cannot answer this question."),
            "guardrail.blocked_message",
        ),
    )

    cassette_dir_raw = raw.get("cassette_dir")
    if cassette_dir_raw is not None:
        _require_str(cassette_dir_raw, "cassette_dir", allow_empty=False)

    replay_chunk_size_raw = raw.get("replay_chunk_size")
    replay_split_offsets_raw = raw.get("replay_split_offsets", [])
    replay_chunk_size, replay_split_offsets = validate_replay_boundaries(
        chunk_size=replay_chunk_size_raw,
        split_offsets=replay_split_offsets_raw,
    )

    return ServerConfig(
        host=host,
        port=port,
        strict_aws=strict_aws,
        error_casing=error_casing,
        cassette_dir=Path(cassette_dir_raw) if cassette_dir_raw else None,
        cassette_mode=cassette_mode,
        replay_chunk_size=replay_chunk_size,
        replay_split_offsets=replay_split_offsets,
        timeout_seconds=timeout_seconds,
        max_captured_requests=max_captured_requests,
        routes=routes,
        guardrail_policy=guardrail_policy,
    )
