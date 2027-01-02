"""Starlette ASGI server for Bedrock Converse, ConverseStream, ApplyGuardrail, and CountTokens."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import socket
import threading
import time
from collections import deque
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .cache_audit import CacheAuditor
from .cassette import (
    CassetteMissError,
    CassetteStore,
    rechunk_stream_events,
    scrub_headers,
    validate_replay_boundaries,
)
from .chaos import ChaosController, format_error_type, make_http_error_response
from .config import RouteConfig, ServerConfig
from .eventstream import CONTENT_TYPE_EVENTSTREAM, encode_event, encode_exception
from .guardrails import (
    evaluate_guardrail,
    extract_guardrail_texts_from_converse,
    extract_texts_from_apply_request,
)
from .translator import (
    bedrock_to_openai_request,
    build_mock_response,
    build_mock_stream_events,
    iter_openai_sse_to_bedrock_events,
    openai_to_bedrock_response,
)
from .validator import (
    BedrockValidationError,
    estimate_converse_input_tokens,
    estimate_tokens,
    validate_converse_request,
)

logger = logging.getLogger("converse_local.server")

MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MB
MAX_SSE_LINE_BYTES = 1024 * 1024  # 1 MB per upstream SSE line
MAX_UPSTREAM_ERR_BYTES = 4096


def _check_json_depth(text: str, max_depth: int = 128) -> None:
    """Reject deeply nested JSON deterministically across all Python versions and OSes."""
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
        elif ch == '"':
            in_string = True
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds maximum of {max_depth}.")
        elif ch in ("}", "]"):
            depth -= 1


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {value!r} is not allowed.")


def _parse_ip_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    clean = host.strip().lower().rstrip(".")
    if not clean:
        return None
    try:
        return ipaddress.ip_address(clean)
    except ValueError:
        pass
    # Handle legacy IPv4 forms accepted by OS resolvers (127.1, 0177.0.0.1, 0x7f000001, 2130706433)
    try:
        return ipaddress.IPv4Address(socket.inet_aton(clean))
    except OSError:
        return None


_BLOCKED_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_BLOCKED_METADATA_IPS = frozenset(
    {
        ipaddress.ip_address("fd00:ec2::254"),
        ipaddress.ip_address("100.100.100.200"),
    }
)


def _normalize_upstream_url(base_url: str) -> str:
    parsed = urlparse(base_url)
    if (
        "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError("Upstream URL must not contain embedded credentials.")
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            "Upstream URL must use http:// or https:// with a valid hostname."
        )
    if parsed.query or parsed.fragment or "?" in base_url or "#" in base_url:
        raise ValueError("Upstream URL must not contain query parameters or fragments.")
    norm_host = parsed.hostname.strip().lower().rstrip(".")
    if norm_host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(
            f"Upstream URL cannot target cloud metadata host {parsed.hostname!r}."
        )
    addr = _parse_ip_address(parsed.hostname)
    if addr is not None:
        mapped = addr.ipv4_mapped if isinstance(addr, ipaddress.IPv6Address) else None
        if (
            addr.is_link_local
            or addr in _BLOCKED_METADATA_IPS
            or (
                mapped is not None
                and (mapped.is_link_local or mapped in _BLOCKED_METADATA_IPS)
            )
        ):
            raise ValueError(
                f"Upstream URL cannot target link-local or metadata address {parsed.hostname!r}."
            )
    clean = base_url.rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host == "localhost":
        return True
    addr = _parse_ip_address(host)
    if addr is None:
        return False
    if addr in _BLOCKED_METADATA_IPS or addr.is_link_local:
        return False
    if addr.is_loopback or addr.is_unspecified or addr.is_private:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        m = addr.ipv4_mapped
        if m in _BLOCKED_METADATA_IPS or m.is_link_local:
            return False
        return m.is_loopback or m.is_unspecified or m.is_private
    return False


async def _read_bounded_error_text(
    resp: httpx.Response, max_bytes: int = MAX_UPSTREAM_ERR_BYTES
) -> str:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        remaining = max_bytes - len(buf)
        if remaining <= 0:
            break
        buf.extend(chunk[:remaining])
        if len(buf) >= max_bytes:
            break
    return buf.decode("utf-8", errors="replace")[:300]


MAX_STREAM_RECORDED_EVENTS = 100_000
MAX_STREAM_GUARD_CHARS = 2 * 1024 * 1024


async def _read_bounded_body(
    resp: httpx.Response, max_bytes: int = MAX_REQUEST_BODY_BYTES
) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        if len(buf) + len(chunk) > max_bytes:
            raise ValueError(f"Upstream response body exceeds maximum size of {max_bytes} bytes.")
        buf.extend(chunk)
    return bytes(buf)


async def _iter_bounded_sse_lines(
    resp: httpx.Response, max_line_bytes: int = MAX_SSE_LINE_BYTES
) -> AsyncIterator[str]:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        if len(buf) + len(chunk) > max_line_bytes * 2:
            # Check if even the first line in this combined buffer exceeds max_line_bytes
            nl_in_chunk = chunk.find(b"\n")
            if nl_in_chunk == -1 and len(buf) + len(chunk) > max_line_bytes:
                raise ValueError(
                    f"Upstream SSE line exceeds maximum size of {max_line_bytes} bytes."
                )
            if nl_in_chunk != -1 and len(buf) + nl_in_chunk > max_line_bytes:
                raise ValueError(
                    f"Upstream SSE line exceeds maximum size of {max_line_bytes} bytes."
                )
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl == -1:
                if len(buf) > max_line_bytes:
                    raise ValueError(
                        f"Upstream SSE line exceeds maximum size of {max_line_bytes} bytes."
                    )
                break
            line_bytes = bytes(buf[:nl])
            del buf[: nl + 1]
            if len(line_bytes) > max_line_bytes:
                raise ValueError(
                    f"Upstream SSE line exceeds maximum size of {max_line_bytes} bytes."
                )
            if line_bytes.endswith(b"\r"):
                line_bytes = line_bytes[:-1]
            yield line_bytes.decode("utf-8", errors="replace")
    if buf:
        if len(buf) > max_line_bytes:
            raise ValueError(
                f"Upstream SSE line exceeds maximum size of {max_line_bytes} bytes."
            )
        if buf.endswith(b"\r"):
            del buf[-1]
        yield buf.decode("utf-8", errors="replace")


def _extract_output_guardrail_texts(content_blocks: list[Any]) -> list[str]:
    """Extract text, reasoning text, and serialized toolUse input for output guardrail checks."""
    texts: list[str] = []
    for block in content_blocks:
        if not isinstance(block, dict):
            continue
        if "text" in block:
            texts.append(str(block["text"]))
        rc = block.get("reasoningContent")
        if isinstance(rc, dict):
            rt = rc.get("reasoningText")
            if isinstance(rt, dict) and "text" in rt:
                texts.append(str(rt["text"]))
        tu = block.get("toolUse")
        if isinstance(tu, dict) and "input" in tu:
            texts.append(json.dumps(tu["input"], separators=(",", ":"), ensure_ascii=False))
    return texts


def _extract_delta_guard_text(delta_obj: dict[str, Any]) -> str:
    """Extract guardable text fragment from a ConverseStream contentBlockDelta.delta."""
    if "text" in delta_obj:
        return str(delta_obj["text"])
    rc = delta_obj.get("reasoningContent")
    if isinstance(rc, dict) and "text" in rc:
        return str(rc["text"])
    tu = delta_obj.get("toolUse")
    if isinstance(tu, dict) and "input" in tu:
        return str(tu["input"])
    return ""


def create_app(config: ServerConfig | None = None) -> Starlette:
    """Create the Starlette ASGI app for converse-local."""
    cfg = config or ServerConfig()
    validate_replay_boundaries(
        chunk_size=cfg.replay_chunk_size,
        split_offsets=cfg.replay_split_offsets,
    )
    chaos = ChaosController(cfg.chaos_rules)
    cache_auditor = CacheAuditor()
    if cfg.cassette_mode != "off" and cfg.cassette_dir is None:
        raise ValueError(f"cassette_dir is required when cassette_mode={cfg.cassette_mode!r}.")
    cassette_store = CassetteStore(cfg.cassette_dir) if cfg.cassette_mode != "off" and cfg.cassette_dir is not None else None
    state_lock = threading.Lock()
    captured_requests: deque[dict[str, Any]] = deque(maxlen=max(0, cfg.max_captured_requests))
    validation_warnings: deque[str] = deque(maxlen=200)

    def _record_request(entry: dict[str, Any]) -> None:
        with state_lock:
            captured_requests.append(entry)

    def _record_warnings(warnings_list: list[str]) -> None:
        if not warnings_list:
            return
        for w in warnings_list:
            logger.warning("converse-local validation warning: %s", w)
        with state_lock:
            validation_warnings.extend(warnings_list)

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "converse-local"})

    async def stats(_request: Request) -> JSONResponse:
        with state_lock:
            req_count = len(captured_requests)
            val_warnings = list(validation_warnings)
        return JSONResponse(
            {
                "requests_count": req_count,
                "cache": cache_auditor.snapshot(),
                "validation_warnings": val_warnings,
            }
        )

    async def _parse_json_body(request: Request) -> dict[str, Any] | JSONResponse:
        origin = request.headers.get("origin")
        if origin:
            origin_host = (urlparse(origin).hostname or "").strip().lower().rstrip(".")
            req_host = (urlparse(f"//{request.headers.get('host', '')}").hostname or "").strip().lower().rstrip(".")
            if origin_host not in ("localhost", "127.0.0.1", "::1") and (
                not req_host or origin_host != req_host
            ):
                return make_http_error_response(
                    "AccessDeniedException",
                    "Cross-origin browser requests are not allowed.",
                    status_code=403,
                )
        cl_header = request.headers.get("content-length")
        if cl_header is not None:
            try:
                cl_val = int(cl_header)
            except ValueError:
                return make_http_error_response(
                    "ValidationException",
                    "Invalid Content-Length header.",
                    status_code=400,
                )
            if cl_val < 0:
                return make_http_error_response(
                    "ValidationException",
                    f"Invalid negative Content-Length header: {cl_val}.",
                    status_code=400,
                )
            if cl_val > MAX_REQUEST_BODY_BYTES:
                return make_http_error_response(
                    "ValidationException",
                    f"Request body exceeds maximum size of {MAX_REQUEST_BODY_BYTES} bytes.",
                    status_code=413,
                )

        buf = bytearray()
        async for chunk in request.stream():
            if len(buf) + len(chunk) > MAX_REQUEST_BODY_BYTES:
                return make_http_error_response(
                    "ValidationException",
                    f"Request body exceeds maximum size of {MAX_REQUEST_BODY_BYTES} bytes.",
                    status_code=413,
                )
            buf.extend(chunk)

        try:
            body = json.loads(buf.decode("utf-8"), parse_constant=_reject_json_constant)
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            return make_http_error_response(
                "ValidationException", f"Invalid JSON request body: {exc}", status_code=400
            )
        if not isinstance(body, dict):
            return make_http_error_response(
                "ValidationException", "Request body must be a JSON object.", status_code=400
            )
        return body

    async def handle_apply_guardrail(request: Request) -> Response:
        guardrail_id = unquote(request.path_params["guardrail_id"])
        guardrail_version = unquote(request.path_params["guardrail_version"])
        payload = await _parse_json_body(request)
        if isinstance(payload, JSONResponse):
            return payload

        _record_request(
            {
                "endpoint": "apply-guardrail",
                "guardrail_id": guardrail_id,
                "guardrail_version": guardrail_version,
                "headers": scrub_headers(dict(request.headers)),
                "payload": payload,
            }
        )

        source = payload.get("source")
        if source not in ("INPUT", "OUTPUT"):
            return make_http_error_response(
                "ValidationException",
                f"ApplyGuardrail 'source' must be 'INPUT' or 'OUTPUT', got {source!r}.",
                status_code=400,
            )
        if not isinstance(payload.get("content", []), list):
            return make_http_error_response(
                "ValidationException",
                "ApplyGuardrail 'content' must be a list of content blocks.",
                status_code=400,
            )

        texts = extract_texts_from_apply_request(payload)
        eval_res = evaluate_guardrail(texts, cfg.guardrail_policy)
        text_units = max(1, (sum(len(t) for t in texts) + 999) // 1000)
        return JSONResponse(eval_res.to_apply_response(text_units=text_units))

    async def handle_count_tokens(request: Request) -> Response:
        model_id = unquote(request.path_params["model_id"])
        payload = await _parse_json_body(request)
        if isinstance(payload, JSONResponse):
            return payload

        _record_request(
            {
                "endpoint": "count-tokens",
                "model_id": model_id,
                "headers": scrub_headers(dict(request.headers)),
                "payload": payload,
            }
        )

        inp = payload.get("input")
        if not isinstance(inp, dict):
            return make_http_error_response(
                "ValidationException",
                "CountTokens 'input' must be an object containing 'converse' or 'invokeModel'.",
                status_code=400,
            )
        if isinstance(inp.get("converse"), dict):
            tokens = estimate_converse_input_tokens(inp["converse"])
        elif isinstance(inp.get("invokeModel"), dict):
            tokens = estimate_tokens(inp["invokeModel"].get("body", ""))
        else:
            return make_http_error_response(
                "ValidationException",
                "CountTokens 'input' must contain 'converse' or 'invokeModel'.",
                status_code=400,
            )
        return JSONResponse({"inputTokens": max(0, tokens)})

    async def handle_converse(request: Request) -> Response:
        t_req_start = time.monotonic()
        raw_model_id = request.path_params["model_id"]
        model_id = unquote(raw_model_id)
        payload = await _parse_json_body(request)
        if isinstance(payload, JSONResponse):
            return payload

        _record_request(
            {
                "endpoint": "converse",
                "model_id": model_id,
                "headers": scrub_headers(dict(request.headers)),
                "payload": payload,
            }
        )

        # 1. Pre-response chaos injection
        pre_err = chaos.next_pre_response_error()
        if pre_err is not None:
            if pre_err.latency_ms > 0:
                await asyncio.sleep(pre_err.latency_ms / 1000.0)
            return make_http_error_response(
                pre_err.error_type,
                pre_err.message or f"Injected {pre_err.error_type} by converse-local.",
                status_code=pre_err.http_status,
            )

        # 2. Bedrock spec validation
        try:
            val_res = validate_converse_request(model_id, payload, strict=cfg.strict_aws)
        except BedrockValidationError as exc:
            return make_http_error_response("ValidationException", str(exc), status_code=400)
        _record_warnings(val_res.warnings)

        est_in_tokens = estimate_converse_input_tokens(payload)

        # 3. Inline guardrailConfig input evaluation
        if isinstance(payload.get("guardrailConfig"), dict):
            texts, _selective = extract_guardrail_texts_from_converse(payload)
            gr_eval = evaluate_guardrail(texts, cfg.guardrail_policy)
            if gr_eval.intervened:
                trace = (
                    gr_eval.to_converse_trace("INPUT")
                    if payload["guardrailConfig"].get("trace") in ("enabled", "enabled_full")
                    else None
                )
                return JSONResponse(
                    build_mock_response(
                        gr_eval.output_text or cfg.guardrail_policy.blocked_message,
                        stop_reason_override="guardrail_intervened",
                        trace=trace,
                        input_tokens=est_in_tokens,
                        latency_ms=max(1, int((time.monotonic() - t_req_start) * 1000)),
                    )
                )

        # 4. Cassette lookup (replay / auto)
        if cassette_store is not None and cfg.cassette_mode in ("replay", "auto"):
            raw_entry = None
            if cfg.cassette_mode == "replay":
                try:
                    raw_entry = cassette_store.get_or_raise_diff("converse", model_id, payload)
                except CassetteMissError as exc:
                    return make_http_error_response(
                        "ResourceNotFoundException", str(exc), status_code=404
                    )
            else:
                raw_entry = cassette_store.get("converse", model_id, payload)
            if raw_entry is not None:
                if not isinstance(raw_entry.response, dict):
                    return make_http_error_response(
                        "InternalServerException",
                        "Corrupt cassette entry: converse response must be a JSON object.",
                        status_code=500,
                    )
                return JSONResponse(raw_entry.response)

        # 5. Resolve route and validate upstream URL BEFORE mutating prompt-cache metrics
        route: RouteConfig = cfg.resolve_route(model_id)
        target_url: str | None = None
        if route.mode == "bridge" and route.upstream_url:
            try:
                target_url = _normalize_upstream_url(route.upstream_url)
            except ValueError as exc:
                return make_http_error_response("ValidationException", str(exc), status_code=400)

        # 6. Multi-turn prompt-cache audit
        cache_out = cache_auditor.evaluate(model_id, payload)
        cache_read = cache_out.cache_read_tokens if val_res.cache_points > 0 else None
        cache_write = cache_out.cache_write_tokens if val_res.cache_points > 0 else None

        # 7. Route execution (bridge or mock)
        if route.mode == "bridge" and target_url is not None:
            upstream_model = route.upstream_model or model_id
            oai_body = bedrock_to_openai_request(payload, upstream_model=upstream_model, stream=False)
            headers = {"Content-Type": "application/json"}
            if route.upstream_api_key:
                headers["Authorization"] = f"Bearer {route.upstream_api_key}"
            t0 = time.monotonic()
            try:
                async with (
                    httpx.AsyncClient(
                        timeout=cfg.timeout_seconds,
                        trust_env=not _is_local_url(target_url),
                        follow_redirects=False,
                    ) as client,
                    client.stream("POST", target_url, json=oai_body, headers=headers) as resp,
                ):
                    latency_ms = max(1, int((time.monotonic() - t0) * 1000))
                    if resp.status_code >= 400:
                        err_text = await _read_bounded_error_text(resp)
                        return make_http_error_response(
                            "ModelErrorException",
                            f"Upstream HTTP {resp.status_code}: {err_text}",
                            status_code=424,
                        )
                    raw_body = await _read_bounded_body(resp)
            except httpx.HTTPError as exc:
                return make_http_error_response(
                    "ServiceUnavailableException",
                    f"Upstream connection error ({type(exc).__name__}).",
                    status_code=503,
                )
            except ValueError as exc:
                return make_http_error_response(
                    "ModelErrorException",
                    f"Upstream response error: {exc}",
                    status_code=424,
                )
            try:
                raw_text = raw_body.decode("utf-8")
                _check_json_depth(raw_text)
                upstream_json = json.loads(raw_text, parse_constant=_reject_json_constant)
            except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                return make_http_error_response(
                    "ModelErrorException",
                    f"Upstream returned invalid JSON: {exc}",
                    status_code=424,
                )
            if not isinstance(upstream_json, dict):
                return make_http_error_response(
                    "ModelErrorException",
                    "Upstream returned non-object JSON.",
                    status_code=424,
                )
            bedrock_resp = openai_to_bedrock_response(
                upstream_json,
                latency_ms=latency_ms,
                cache_points=val_res.cache_points,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )
        else:
            bedrock_resp = build_mock_response(
                route.mock_reply,
                tool_calls=route.mock_tool_calls or None,
                reasoning_text=route.mock_reasoning,
                redacted_reasoning=route.mock_redacted_reasoning,
                cache_points=val_res.cache_points,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                input_tokens=est_in_tokens,
                latency_ms=max(1, int((time.monotonic() - t_req_start) * 1000)),
            )

        # 7. Inline guardrailConfig output evaluation (text + reasoning + toolUse input)
        if isinstance(payload.get("guardrailConfig"), dict):
            msg_content = bedrock_resp.get("output", {}).get("message", {}).get("content", [])
            assistant_texts = _extract_output_guardrail_texts(msg_content)
            if assistant_texts:
                gr_out = evaluate_guardrail(assistant_texts, cfg.guardrail_policy)
                if gr_out.intervened:
                    bedrock_resp["output"]["message"]["content"] = [
                        {"text": gr_out.output_text or cfg.guardrail_policy.blocked_message}
                    ]
                    bedrock_resp["stopReason"] = "guardrail_intervened"
                    if payload["guardrailConfig"].get("trace") in ("enabled", "enabled_full"):
                        bedrock_resp["trace"] = gr_out.to_converse_trace("OUTPUT")
                    return JSONResponse(bedrock_resp)

        if cassette_store is not None and cfg.cassette_mode in ("record", "auto"):
            cassette_store.record("converse", model_id, payload, bedrock_resp)

        return JSONResponse(bedrock_resp)

    async def handle_converse_stream(request: Request) -> Response:
        t_req_start = time.monotonic()
        raw_model_id = request.path_params["model_id"]
        model_id = unquote(raw_model_id)
        payload = await _parse_json_body(request)
        if isinstance(payload, JSONResponse):
            return payload

        _record_request(
            {
                "endpoint": "converse-stream",
                "model_id": model_id,
                "headers": scrub_headers(dict(request.headers)),
                "payload": payload,
            }
        )

        # 1. Pre-response HTTP chaos
        pre_err = chaos.next_pre_response_error()
        if pre_err is not None:
            if pre_err.latency_ms > 0:
                await asyncio.sleep(pre_err.latency_ms / 1000.0)
            return make_http_error_response(
                pre_err.error_type,
                pre_err.message or f"Injected {pre_err.error_type} by converse-local.",
                status_code=pre_err.http_status,
            )

        # 2. Bedrock spec validation
        try:
            val_res = validate_converse_request(model_id, payload, strict=cfg.strict_aws)
        except BedrockValidationError as exc:
            return make_http_error_response("ValidationException", str(exc), status_code=400)
        _record_warnings(val_res.warnings)

        est_in_tokens = estimate_converse_input_tokens(payload)

        # 3. Inline guardrailConfig input evaluation
        if isinstance(payload.get("guardrailConfig"), dict):
            texts, _selective = extract_guardrail_texts_from_converse(payload)
            gr_eval = evaluate_guardrail(texts, cfg.guardrail_policy)
            if gr_eval.intervened:
                trace = (
                    gr_eval.to_converse_trace("INPUT")
                    if payload["guardrailConfig"].get("trace") in ("enabled", "enabled_full")
                    else None
                )
                intervened_events = build_mock_stream_events(
                    gr_eval.output_text or cfg.guardrail_policy.blocked_message,
                    stop_reason_override="guardrail_intervened",
                    trace=trace,
                    input_tokens=est_in_tokens,
                    latency_ms=max(1, int((time.monotonic() - t_req_start) * 1000)),
                )

                async def _gr_stream() -> AsyncIterator[bytes]:
                    for ev_type, ev_payload in intervened_events:
                        yield encode_event(ev_type, ev_payload)

                return StreamingResponse(_gr_stream(), media_type=CONTENT_TYPE_EVENTSTREAM)

        # 4. Cassette replay check BEFORE consuming mid-stream chaos rules
        replayed_events: list[tuple[str, dict[str, Any]]] | None = None
        if cassette_store is not None and cfg.cassette_mode in ("replay", "auto"):
            raw_entry = None
            if cfg.cassette_mode == "replay":
                try:
                    raw_entry = cassette_store.get_or_raise_diff("converse-stream", model_id, payload)
                except CassetteMissError as exc:
                    return make_http_error_response(
                        "ResourceNotFoundException", str(exc), status_code=404
                    )
            else:
                raw_entry = cassette_store.get("converse-stream", model_id, payload)
            if raw_entry is not None:
                if not isinstance(raw_entry.response, list) or any(
                    not isinstance(ev, (list, tuple))
                    or len(ev) != 2
                    or not isinstance(ev[0], str)
                    or not isinstance(ev[1], dict)
                    for ev in raw_entry.response
                ):
                    return make_http_error_response(
                        "InternalServerException",
                        "Corrupt cassette entry: converse-stream response must be a list of [event_type, payload] pairs.",
                        status_code=500,
                    )
                replayed_events = [(ev[0], ev[1]) for ev in raw_entry.response]
        if replayed_events is not None:
            snap_chunk_size, snap_split_offsets = cfg.get_replay_boundaries()
            if snap_chunk_size is not None or snap_split_offsets:
                try:
                    replayed_events = rechunk_stream_events(
                        replayed_events,
                        chunk_size=snap_chunk_size,
                        split_offsets=snap_split_offsets,
                    )
                except ValueError as exc:
                    return make_http_error_response("ValidationException", str(exc), status_code=400)

        route: RouteConfig = cfg.resolve_route(model_id)

        # Validate upstream URL BEFORE mutating prompt-cache metrics or consuming chaos rules
        target_url: str | None = None
        if replayed_events is None and route.mode == "bridge" and route.upstream_url:
            try:
                target_url = _normalize_upstream_url(route.upstream_url)
            except ValueError as exc:
                return make_http_error_response("ValidationException", str(exc), status_code=400)

        # 5. Multi-turn prompt-cache audit (skipped on cassette replay, matching handle_converse)
        cache_read: int | None = None
        cache_write: int | None = None
        if replayed_events is None:
            cache_out = cache_auditor.evaluate(model_id, payload)
            cache_read = cache_out.cache_read_tokens if val_res.cache_points > 0 else None
            cache_write = cache_out.cache_write_tokens if val_res.cache_points > 0 else None

        mid_err = chaos.next_mid_stream_error()

        async def _event_source() -> AsyncIterator[tuple[str, dict[str, Any]]]:
            if replayed_events is not None:
                for ev in replayed_events:
                    yield ev
                return

            if route.mode == "bridge" and target_url is not None:
                upstream_model = route.upstream_model or model_id
                oai_body = bedrock_to_openai_request(
                    payload, upstream_model=upstream_model, stream=True
                )
                headers = {"Content-Type": "application/json"}
                if route.upstream_api_key:
                    headers["Authorization"] = f"Bearer {route.upstream_api_key}"
                try:
                    async with (
                        httpx.AsyncClient(
                            timeout=cfg.timeout_seconds,
                            trust_env=not _is_local_url(target_url),
                            follow_redirects=False,
                        ) as client,
                        client.stream(
                            "POST",
                            target_url,
                            json=oai_body,
                            headers=headers,
                        ) as resp,
                    ):
                        if resp.status_code >= 400:
                            err_text = await _read_bounded_error_text(resp)
                            yield (
                                "__exception__",
                                {
                                    "type": format_error_type(
                                        "ModelStreamErrorException", cfg.error_casing
                                    ),
                                    "message": f"Upstream HTTP {resp.status_code}: {err_text}",
                                },
                            )
                            return
                        async for ev in iter_openai_sse_to_bedrock_events(
                            _iter_bounded_sse_lines(resp),
                            cache_points=val_res.cache_points,
                            cache_read_tokens=cache_read,
                            cache_write_tokens=cache_write,
                        ):
                            yield ev
                except ValueError as exc:
                    yield (
                        "__exception__",
                        {
                            "type": format_error_type(
                                "ModelStreamErrorException", cfg.error_casing
                            ),
                            "message": f"Upstream stream error: {exc}",
                        },
                    )
                except httpx.HTTPError as exc:
                    yield (
                        "__exception__",
                        {
                            "type": format_error_type(
                                "ServiceUnavailableException", cfg.error_casing
                            ),
                            "message": f"Upstream connection error ({type(exc).__name__}).",
                        },
                    )
                return

            for ev in build_mock_stream_events(
                route.mock_reply,
                tool_calls=route.mock_tool_calls or None,
                reasoning_text=route.mock_reasoning,
                redacted_reasoning=route.mock_redacted_reasoning,
                cache_points=val_res.cache_points,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                input_tokens=est_in_tokens,
                latency_ms=max(1, int((time.monotonic() - t_req_start) * 1000)),
            ):
                yield ev

        gr_cfg = (
            payload.get("guardrailConfig")
            if isinstance(payload.get("guardrailConfig"), dict)
            else None
        )
        out_guard_enabled = gr_cfg is not None and replayed_events is None
        out_guard_mode = str(gr_cfg.get("streamProcessingMode", "sync")) if gr_cfg else "sync"
        out_guard_trace = bool(
            gr_cfg and gr_cfg.get("trace") in ("enabled", "enabled_full")
        )
        should_record = (
            cassette_store is not None
            and cfg.cassette_mode in ("record", "auto")
            and replayed_events is None
        )

        async def _binary_stream() -> AsyncIterator[bytes]:
            delta_count = 0
            recorded: list[list[Any]] = []
            interrupted = False

            # Mid-stream output guardrail state
            acc_output_blocks: dict[int, list[str]] = {}
            acc_output_chars = 0
            max_term_len = max((len(t) for t in cfg.guardrail_policy.blocked_terms if t), default=0)
            guard_tail_len = min(MAX_STREAM_GUARD_CHARS, max(2048, max_term_len))
            sync_tails: dict[int, str] = {}
            sync_bufs: dict[int, list[tuple[str, dict[str, Any]]]] = {}
            sync_buf_total = 0
            async_tail = ""
            async_last_block_idx: int | None = None
            open_block_idx: int | None = None
            max_block_idx = -1
            recording_overflow = False

            def _record_event_if_enabled(ev_t: str, ev_p: dict[str, Any]) -> None:
                nonlocal recording_overflow
                if not should_record or recording_overflow:
                    return
                if len(recorded) < MAX_STREAM_RECORDED_EVENTS:
                    recorded.append([ev_t, ev_p])
                else:
                    recording_overflow = True
                    _record_warnings(
                        [
                            f"Cassette recording skipped for {model_id!r}: "
                            f"exceeded MAX_STREAM_RECORDED_EVENTS ({MAX_STREAM_RECORDED_EVENTS})."
                        ]
                    )

            def _emit_guardrail_intervention(
                gr_eval_obj: Any, *, close_idx: int | None, next_idx: int
            ) -> list[bytes]:
                frames: list[bytes] = []
                if close_idx is not None:
                    frames.append(
                        encode_event("contentBlockStop", {"contentBlockIndex": close_idx})
                    )
                blocked_txt = gr_eval_obj.output_text or cfg.guardrail_policy.blocked_message
                out_tok = max(1, len(blocked_txt) // 4)
                usage_obj: dict[str, int] = {
                    "inputTokens": est_in_tokens,
                    "outputTokens": out_tok,
                    "totalTokens": est_in_tokens + out_tok,
                }
                if cache_read is not None or cache_write is not None:
                    usage_obj["cacheReadInputTokens"] = int(cache_read or 0)
                    usage_obj["cacheWriteInputTokens"] = int(cache_write or 0)
                frames.append(
                    encode_event(
                        "contentBlockDelta",
                        {"contentBlockIndex": next_idx, "delta": {"text": blocked_txt}},
                    )
                )
                frames.append(encode_event("contentBlockStop", {"contentBlockIndex": next_idx}))
                frames.append(encode_event("messageStop", {"stopReason": "guardrail_intervened"}))
                meta: dict[str, Any] = {
                    "usage": usage_obj,
                    "metrics": {"latencyMs": max(1, int((time.monotonic() - t_req_start) * 1000))},
                }
                if out_guard_trace:
                    meta["trace"] = gr_eval_obj.to_converse_trace("OUTPUT")
                frames.append(encode_event("metadata", meta))
                return frames

            async def _emit_mid_exception(msg: str) -> bytes:
                assert mid_err is not None
                if mid_err.latency_ms > 0:
                    await asyncio.sleep(mid_err.latency_ms / 1000.0)
                exc_name = format_error_type(mid_err.error_type, mid_err.casing)
                return encode_exception(exc_name, mid_err.message or msg)

            async for event_type, event_payload in _event_source():
                if event_type == "__exception__":
                    yield encode_exception(event_payload["type"], event_payload["message"])
                    interrupted = True
                    break

                if (
                    event_type == "contentBlockDelta"
                    and mid_err is not None
                    and mid_err.after_chunks == 0
                ):
                    exc_name = format_error_type(mid_err.error_type, mid_err.casing)
                    yield await _emit_mid_exception(
                        f"Injected mid-stream {exc_name} after 0 chunks."
                    )
                    interrupted = True
                    break

                # Track block indices for output guardrail handling
                b_idx = event_payload.get("contentBlockIndex")
                valid_b_idx = isinstance(b_idx, int) and not isinstance(b_idx, bool)
                if valid_b_idx and b_idx > max_block_idx:
                    max_block_idx = b_idx

                if out_guard_enabled and out_guard_mode == "sync":
                    # Buffer every content block independently until its contentBlockStop
                    if event_type == "contentBlockStart" and valid_b_idx:
                        if sync_buf_total >= MAX_STREAM_RECORDED_EVENTS:
                            yield encode_exception(
                                format_error_type("ModelStreamErrorException", cfg.error_casing),
                                f"Sync output guardrail buffer exceeded {MAX_STREAM_RECORDED_EVENTS} events.",
                            )
                            interrupted = True
                            break
                        sync_bufs.setdefault(b_idx, []).append((event_type, event_payload))
                        sync_buf_total += 1
                        continue

                    if event_type == "contentBlockDelta" and valid_b_idx:
                        delta_obj = event_payload.get("delta") or {}
                        guard_piece = _extract_delta_guard_text(delta_obj)
                        if sync_buf_total >= MAX_STREAM_RECORDED_EVENTS:
                            yield encode_exception(
                                format_error_type("ModelStreamErrorException", cfg.error_casing),
                                f"Sync output guardrail buffer exceeded {MAX_STREAM_RECORDED_EVENTS} events.",
                            )
                            interrupted = True
                            break
                        if guard_piece:
                            if acc_output_chars < MAX_STREAM_GUARD_CHARS:
                                remaining_guard = MAX_STREAM_GUARD_CHARS - acc_output_chars
                                clipped = guard_piece[:remaining_guard]
                                acc_output_blocks.setdefault(b_idx, []).append(clipped)
                                acc_output_chars += len(clipped)
                                sync_tails[b_idx] = (sync_tails.get(b_idx, "") + guard_piece)[
                                    -guard_tail_len:
                                ]
                            else:
                                # Past 2 MiB cap: continue sliding-window scanning so unsafe content cannot slip through
                                scan_win = sync_tails.get(b_idx, "") + guard_piece
                                gr_overflow = evaluate_guardrail([scan_win], cfg.guardrail_policy)
                                sync_tails[b_idx] = scan_win[-guard_tail_len:]
                                if gr_overflow.intervened:
                                    for frame in _emit_guardrail_intervention(
                                        gr_overflow, close_idx=None, next_idx=b_idx
                                    ):
                                        yield frame
                                    sync_bufs.clear()
                                    interrupted = True
                                    break
                        sync_bufs.setdefault(b_idx, []).append((event_type, event_payload))
                        sync_buf_total += 1
                        continue

                    if event_type == "contentBlockStop" and valid_b_idx and b_idx in sync_bufs:
                        block_events = sync_bufs.pop(b_idx)
                        sync_buf_total -= len(block_events)
                        block_events.append((event_type, event_payload))
                        block_texts = [
                            "".join(parts) for _, parts in sorted(acc_output_blocks.items())
                        ]
                        gr_out = evaluate_guardrail(block_texts, cfg.guardrail_policy)
                        if gr_out.intervened:
                            for frame in _emit_guardrail_intervention(
                                gr_out, close_idx=None, next_idx=b_idx
                            ):
                                yield frame
                            sync_bufs.clear()
                            interrupted = True
                            break
                        for buf_t, buf_p in block_events:
                            yield encode_event(buf_t, buf_p)
                            _record_event_if_enabled(buf_t, buf_p)
                            if buf_t == "contentBlockDelta":
                                delta_count += 1
                                if (
                                    mid_err is not None
                                    and mid_err.after_chunks is not None
                                    and mid_err.after_chunks > 0
                                    and delta_count >= mid_err.after_chunks
                                ):
                                    exc_name = format_error_type(
                                        mid_err.error_type, mid_err.casing
                                    )
                                    yield await _emit_mid_exception(
                                        f"Injected mid-stream {exc_name} after {delta_count} chunks."
                                    )
                                    interrupted = True
                                    break
                        if interrupted:
                            break
                        continue

                if event_type in ("contentBlockStart", "contentBlockDelta") and valid_b_idx:
                    open_block_idx = b_idx
                elif event_type == "contentBlockStop" and b_idx == open_block_idx:
                    open_block_idx = None

                yield encode_event(event_type, event_payload)
                _record_event_if_enabled(event_type, event_payload)

                if (
                    out_guard_enabled
                    and out_guard_mode == "async"
                    and event_type == "contentBlockDelta"
                ):
                    delta_obj = event_payload.get("delta") or {}
                    guard_piece = _extract_delta_guard_text(delta_obj)
                    if guard_piece:
                        # Incremental sliding window with block-boundary separator
                        sep = (
                            "\n"
                            if async_last_block_idx is not None
                            and valid_b_idx
                            and b_idx != async_last_block_idx
                            else ""
                        )
                        if valid_b_idx:
                            async_last_block_idx = b_idx
                        scan_window = async_tail + sep + guard_piece
                        gr_out = evaluate_guardrail([scan_window], cfg.guardrail_policy)
                        async_tail = scan_window[-guard_tail_len:]
                        if gr_out.intervened:
                            for frame in _emit_guardrail_intervention(
                                gr_out, close_idx=open_block_idx, next_idx=max_block_idx + 1
                            ):
                                yield frame
                            interrupted = True
                            break

                if event_type == "contentBlockDelta":
                    delta_count += 1
                    if (
                        mid_err is not None
                        and mid_err.after_chunks is not None
                        and mid_err.after_chunks > 0
                        and delta_count >= mid_err.after_chunks
                    ):
                        exc_name = format_error_type(mid_err.error_type, mid_err.casing)
                        yield await _emit_mid_exception(
                            f"Injected mid-stream {exc_name} after {delta_count} chunks."
                        )
                        interrupted = True
                        break

            # Flush or block any remaining sync-buffered deltas if upstream truncated before contentBlockStop
            if not interrupted and sync_bufs:
                block_texts = ["".join(parts) for _, parts in sorted(acc_output_blocks.items())]
                gr_out = evaluate_guardrail(block_texts, cfg.guardrail_policy)
                if gr_out.intervened:
                    next_idx = min(sync_bufs.keys()) if sync_bufs else max_block_idx + 1
                    for frame in _emit_guardrail_intervention(
                        gr_out, close_idx=None, next_idx=next_idx
                    ):
                        yield frame
                    interrupted = True
                else:
                    for rem_idx in sorted(sync_bufs):
                        for buf_t, buf_p in sync_bufs[rem_idx]:
                            yield encode_event(buf_t, buf_p)
                            _record_event_if_enabled(buf_t, buf_p)
                            if buf_t == "contentBlockDelta":
                                delta_count += 1
                                if (
                                    mid_err is not None
                                    and mid_err.after_chunks is not None
                                    and mid_err.after_chunks > 0
                                    and delta_count >= mid_err.after_chunks
                                ):
                                    exc_name = format_error_type(mid_err.error_type, mid_err.casing)
                                    yield await _emit_mid_exception(
                                        f"Injected mid-stream {exc_name} after {delta_count} chunks."
                                    )
                                    interrupted = True
                                    break
                        if interrupted:
                            break
                sync_bufs.clear()

            if not interrupted and mid_err is not None and mid_err.after_chunks == 0:
                exc_name = format_error_type(mid_err.error_type, mid_err.casing)
                yield await _emit_mid_exception(
                    f"Injected mid-stream {exc_name} after 0 chunks."
                )
                interrupted = True

            if not interrupted and should_record and not recording_overflow and cassette_store is not None:
                cassette_store.record("converse-stream", model_id, payload, recorded)

        return StreamingResponse(_binary_stream(), media_type=CONTENT_TYPE_EVENTSTREAM)

    routes = [
        Route("/healthz", healthz, methods=["GET"]),
        Route("/_converse_local/stats", stats, methods=["GET"]),
        Route(
            "/guardrail/{guardrail_id:path}/version/{guardrail_version}/apply",
            handle_apply_guardrail,
            methods=["POST"],
        ),
        Route("/model/{model_id:path}/count-tokens", handle_count_tokens, methods=["POST"]),
        Route("/model/{model_id:path}/converse", handle_converse, methods=["POST"]),
        Route("/model/{model_id:path}/converse-stream", handle_converse_stream, methods=["POST"]),
    ]

    app = Starlette(routes=routes)
    app.state.config = cfg
    app.state.chaos = chaos
    app.state.cache_auditor = cache_auditor
    app.state.requests = captured_requests
    app.state.cassette_store = cassette_store
    app.state.validation_warnings = validation_warnings
    return app
