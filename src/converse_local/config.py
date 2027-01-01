"""Configuration dataclasses and TOML loader for converse-local."""

from __future__ import annotations

import fnmatch
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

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
    upstream_api_key: str | None = None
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
    port: int = 8787
    strict_aws: bool = False
    error_casing: ErrorCasing = "camel"
    cassette_dir: Path | None = None
    cassette_mode: CassetteMode = "off"
    timeout_seconds: float = 120.0
    max_captured_requests: int = 1000
    routes: list[RouteConfig] = field(default_factory=lambda: [RouteConfig()])
    chaos_rules: list[ChaosRule] = field(default_factory=list)
    guardrail_policy: GuardrailPolicy = field(default_factory=GuardrailPolicy)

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
        raise ValueError(f"Invalid {name} {val!r}; expected {'string' if allow_empty else 'non-empty string'}.")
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


def load_config(path: str | Path) -> ServerConfig:
    """Load and validate ServerConfig from a TOML file."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))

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

    port = _require_int(raw.get("port", 8787), "port")
    if not (0 <= port <= 65535):
        raise ValueError(f"Invalid port {port}; expected 0..65535.")

    timeout_raw = raw.get("timeout_seconds", 120.0)
    if not isinstance(timeout_raw, (int, float)) or isinstance(timeout_raw, bool):
        raise ValueError(f"Invalid timeout_seconds {timeout_raw!r}; expected positive number.")
    timeout_seconds = float(timeout_raw)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"Invalid timeout_seconds {timeout_seconds}; must be finite and > 0.")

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
        routes.append(
            RouteConfig(
                model_pattern=_require_str(
                    r.get("model_pattern", "*"), f"routes[{idx}].model_pattern", allow_empty=False
                ),
                mode=route_mode,
                upstream_url=_require_opt_str(r.get("upstream_url"), f"routes[{idx}].upstream_url"),
                upstream_api_key=_require_opt_str(
                    r.get("upstream_api_key"), f"routes[{idx}].upstream_api_key"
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
    guardrail_policy = GuardrailPolicy(
        blocked_terms=_require_str_list(gr.get("blocked_terms", []), "guardrail.blocked_terms"),
        blocked_patterns=_require_str_list(
            gr.get("blocked_patterns", []), "guardrail.blocked_patterns"
        ),
        block_pii=_require_bool(gr.get("block_pii", False), "guardrail.block_pii"),
        blocked_message=_require_str(
            gr.get("blocked_message", "Sorry, the model cannot answer this question."),
            "guardrail.blocked_message",
        ),
    )

    cassette_dir_raw = raw.get("cassette_dir")
    if cassette_dir_raw is not None:
        _require_str(cassette_dir_raw, "cassette_dir", allow_empty=False)

    return ServerConfig(
        host=host,
        port=port,
        strict_aws=strict_aws,
        error_casing=error_casing,
        cassette_dir=Path(cassette_dir_raw) if cassette_dir_raw else None,
        cassette_mode=cassette_mode,
        timeout_seconds=timeout_seconds,
        max_captured_requests=max_captured_requests,
        routes=routes,
        guardrail_policy=guardrail_policy,
    )
