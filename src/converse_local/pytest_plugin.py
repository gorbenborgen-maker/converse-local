"""In-process server handle and pytest fixture for zero-setup Bedrock CI tests."""

from __future__ import annotations

import dataclasses
import socket
import threading
import time
from typing import Any

import httpx
import uvicorn

from .chaos import MAX_LATENCY_MS
from .config import ChaosRule, ErrorCasing, RouteConfig, ServerConfig
from .guardrails import GuardrailPolicy
from .server import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ConverseLocalServer:
    """Context manager running converse-local on an ephemeral localhost port."""

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.port = _find_free_port()
        if config is None:
            self.config = ServerConfig(host="127.0.0.1", port=self.port)
        else:
            self.config = dataclasses.replace(
                config,
                host="127.0.0.1",
                port=self.port,
                routes=[dataclasses.replace(r, mock_tool_calls=list(r.mock_tool_calls)) for r in config.routes],
                chaos_rules=[dataclasses.replace(r) for r in config.chaos_rules],
                guardrail_policy=GuardrailPolicy(
                    blocked_terms=list(config.guardrail_policy.blocked_terms),
                    blocked_patterns=list(config.guardrail_policy.blocked_patterns),
                    block_pii=config.guardrail_policy.block_pii,
                    blocked_message=config.guardrail_policy.blocked_message,
                ),
            )
        self.app = create_app(self.config)
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def endpoint_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def requests(self) -> list[dict[str, Any]]:
        return list(self.app.state.requests)

    def cache_stats(self) -> dict[str, Any]:
        """Return multi-turn prompt-cache hit/miss counts and drift warnings."""
        return self.app.state.cache_auditor.snapshot()

    def set_guardrail_policy(
        self,
        *,
        blocked_terms: list[str] | None = None,
        blocked_patterns: list[str] | None = None,
        block_pii: bool = False,
        blocked_message: str = "Sorry, the model cannot answer this question.",
    ) -> None:
        """Configure deterministic local Bedrock Guardrail rules."""
        self.config.guardrail_policy = GuardrailPolicy(
            blocked_terms=list(blocked_terms or []),
            blocked_patterns=list(blocked_patterns or []),
            block_pii=block_pii,
            blocked_message=blocked_message,
        )

    def inject_error(
        self,
        error_type: str = "throttlingException",
        *,
        after_chunks: int | None = None,
        http_status: int | None = None,
        message: str | None = None,
        casing: ErrorCasing = "camel",
        hits: int | None = 1,
        latency_ms: int = 0,
    ) -> None:
        """Schedule a deterministic HTTP or mid-stream fault for subsequent requests."""
        if after_chunks is not None and after_chunks < 0:
            raise ValueError(f"after_chunks must be >= 0, got {after_chunks}.")
        if hits is not None and hits < 1:
            raise ValueError(f"hits must be >= 1, got {hits}.")
        if latency_ms < 0 or latency_ms > MAX_LATENCY_MS:
            raise ValueError(f"latency_ms must be between 0 and {MAX_LATENCY_MS}, got {latency_ms}.")
        self.app.state.chaos.add(
            ChaosRule(
                error_type=error_type,
                after_chunks=after_chunks,
                http_status=http_status,
                message=message,
                casing=casing,
                remaining_hits=hits,
                latency_ms=latency_ms,
            )
        )

    def clear_errors(self) -> None:
        self.app.state.chaos.clear()

    def set_replay_boundaries(
        self,
        *,
        chunk_size: int | None = None,
        split_offsets: tuple[int, ...] | list[int] | None = (),
    ) -> None:
        """Configure deterministic stream boundary re-splitting for replayed toolUse deltas."""
        self.config.set_replay_boundaries(
            chunk_size=chunk_size,
            split_offsets=split_offsets,
        )

    def set_mock_response(
        self, reply: str, *, tool_calls: list[dict[str, Any]] | None = None
    ) -> None:
        self.config.routes = [
            RouteConfig(
                model_pattern="*",
                mode="mock",
                mock_reply=reply,
                mock_tool_calls=list(tool_calls or []),
            )
        ]

    def start(self) -> ConverseLocalServer:
        if self._thread is not None and self._thread.is_alive():
            return self
        uv_config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            ws="none",
            log_level="error",
            access_log=False,
        )
        self._server = uvicorn.Server(uv_config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        deadline = time.monotonic() + 5.0
        with httpx.Client(trust_env=False, timeout=0.2) as client:
            while time.monotonic() < deadline:
                if self._thread is not None and not self._thread.is_alive():
                    break
                try:
                    resp = client.get(f"{self.endpoint_url}/healthz")
                    if resp.status_code == 200:
                        return self
                except httpx.HTTPError:
                    time.sleep(0.02)
        self.stop()
        raise RuntimeError(f"converse-local failed to start on {self.endpoint_url}")

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._server = None
        self._thread = None

    def __enter__(self) -> ConverseLocalServer:  # noqa: PYI034
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


try:  # Optional pytest integration when pytest is installed
    import pytest

    @pytest.fixture
    def converse_local(monkeypatch: pytest.MonkeyPatch):  # type: ignore[misc]
        """Start an isolated converse-local server and wire boto3 env vars automatically."""
        with ConverseLocalServer() as srv:
            monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", srv.endpoint_url)
            monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
            monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
            monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
            yield srv

except ImportError:  # pragma: no cover
    pass
