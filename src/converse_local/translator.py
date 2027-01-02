"""Bidirectional translator between AWS Bedrock Converse and OpenAI Chat Completions."""

from __future__ import annotations

import base64
import hashlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, float) and not val.is_integer():
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _make_reasoning_signature(reasoning_text: str) -> str:
    digest = hashlib.sha256(reasoning_text.encode("utf-8")).hexdigest()[:24]
    return f"converse_local_sig_{digest}"


def _make_redacted_reasoning_b64(seed: str = "converse-local-redacted") -> str:
    return base64.b64encode(seed.encode("utf-8")).decode("ascii")


class _StreamThinkSplitter:
    """Linear-time incremental <think>...</think> tag splitter supporting nesting and chunk boundaries."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._depth = 0
        self._buf = ""

    def feed(self, chunk: str, *, final: bool = False) -> list[tuple[bool, str]]:
        """Return list of (is_reasoning, text_piece) segments in strict O(n) time."""
        buf = self._buf + chunk
        n = len(buf)
        pos = 0
        out: list[tuple[bool, str]] = []
        open_len = len(self._OPEN)
        close_len = len(self._CLOSE)

        # Cache next tag positions so missing tags (-1) are never re-scanned.
        next_open: int | None = None
        next_close: int | None = None

        while pos < n:
            if next_open is None or (next_open != -1 and next_open < pos):
                next_open = buf.find(self._OPEN, pos)

            if self._depth == 0:
                if next_open != -1:
                    if next_open > pos:
                        out.append((False, buf[pos:next_open]))
                    pos = next_open + open_len
                    self._depth += 1
                    continue
                if final:
                    out.append((False, buf[pos:]))
                    pos = n
                    break
                rem = n - pos
                hold = 0
                max_check = min(rem, open_len - 1)
                for k in range(max_check, 0, -1):
                    if self._OPEN.startswith(buf[n - k :]):
                        hold = k
                        break
                emit_end = n - hold
                if emit_end > pos:
                    out.append((False, buf[pos:emit_end]))
                    pos = emit_end
                break

            if next_close is None or (next_close != -1 and next_close < pos):
                next_close = buf.find(self._CLOSE, pos)

            if next_open != -1 and (next_close == -1 or next_open < next_close):
                if next_open > pos:
                    out.append((True, buf[pos:next_open]))
                pos = next_open + open_len
                self._depth += 1
                continue
            if next_close != -1:
                if next_close > pos:
                    out.append((True, buf[pos:next_close]))
                pos = next_close + close_len
                self._depth -= 1
                continue
            if final:
                out.append((True, buf[pos:]))
                pos = n
                break
            rem = n - pos
            hold = 0
            max_check = min(rem, close_len - 1)
            for k in range(max_check, 0, -1):
                tail = buf[n - k :]
                if self._CLOSE.startswith(tail) or self._OPEN.startswith(tail):
                    hold = k
                    break
            emit_end = n - hold
            if emit_end > pos:
                out.append((True, buf[pos:emit_end]))
                pos = emit_end
            break

        self._buf = buf[pos:] if pos < n else ""
        return out

def _split_think_tags(text: str) -> tuple[str, str]:
    """Extract inline <think>...</think> blocks into (reasoning_text, remaining_text) in linear time."""
    if "<think>" not in text:
        return "", text
    splitter = _StreamThinkSplitter()
    reasoning_parts: list[str] = []
    text_parts: list[str] = []
    for is_reasoning, piece in splitter.feed(text, final=True):
        if is_reasoning:
            if piece.strip():
                reasoning_parts.append(piece.strip())
        elif piece:
            text_parts.append(piece)
    reasoning = "\n".join(reasoning_parts)
    remaining = "".join(text_parts)
    if reasoning:
        remaining = remaining.lstrip("\n")
    return reasoning, remaining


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


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    """Ensure toolUse.input is always a JSON object (dict) for sync Converse responses."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            _check_json_depth(stripped)
            parsed = json.loads(
                stripped,
                parse_constant=lambda tok: (_ for _ in ()).throw(
                    ValueError(f"Non-standard JSON constant: {tok!r}")
                ),
            )
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
        except (json.JSONDecodeError, ValueError, RecursionError):
            return {"_raw": raw}
    return {"value": raw}


def _map_finish_reason(reason: Any) -> str:
    if not isinstance(reason, str) or not reason:
        return "end_turn"
    mapping = {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "length": "max_tokens",
        "content_filter": "content_filtered",
    }
    return mapping.get(reason, "end_turn")


def bedrock_to_openai_request(
    payload: dict[str, Any],
    *,
    upstream_model: str,
    stream: bool = False,
) -> dict[str, Any]:
    """Translate a Bedrock Converse / ConverseStream request body to OpenAI /v1/chat/completions."""
    openai_messages: list[dict[str, Any]] = []

    system_parts: list[str] = []
    for block in payload.get("system", []):
        if isinstance(block, dict) and "text" in block:
            system_parts.append(str(block["text"]))
    if system_parts:
        openai_messages.append({"role": "system", "content": "\n".join(system_parts)})

    for msg in payload.get("messages", []):
        role = msg.get("role", "user")
        content_blocks = msg.get("content", [])

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content_blocks:
                if not isinstance(block, dict):
                    continue
                if "text" in block:
                    text_parts.append(str(block["text"]))
                elif "toolUse" in block:
                    tu = block["toolUse"]
                    tool_calls.append(
                        {
                            "id": str(tu.get("toolUseId", f"tooluse_{uuid.uuid4().hex[:12]}")),
                            "type": "function",
                            "function": {
                                "name": str(tu.get("name", "")),
                                "arguments": json.dumps(
                                    tu.get("input", {}), separators=(",", ":"), ensure_ascii=False
                                ),
                            },
                        }
                    )
                # reasoningContent blocks are intentionally preserved in Bedrock history
                # without polluting OpenAI assistant text content.
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            openai_messages.append(assistant_msg)
            continue

        user_text_parts: list[str] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            if "toolResult" in block:
                tr = block["toolResult"]
                tr_id = str(tr.get("toolUseId", ""))
                tr_content_parts: list[str] = []
                for item in tr.get("content", []):
                    if isinstance(item, dict):
                        if "text" in item:
                            tr_content_parts.append(str(item["text"]))
                        elif "json" in item:
                            tr_content_parts.append(
                                json.dumps(item["json"], separators=(",", ":"), ensure_ascii=False)
                            )
                body_text = "\n".join(tr_content_parts)
                if tr.get("status") == "error":
                    body_text = f"[TOOL ERROR]\n{body_text}" if body_text else "[TOOL ERROR]"
                openai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr_id,
                        "content": body_text,
                    }
                )
            elif "text" in block:
                user_text_parts.append(str(block["text"]))
            elif "guardContent" in block and isinstance(block["guardContent"], dict):
                gc_text = block["guardContent"].get("text")
                if isinstance(gc_text, dict) and "text" in gc_text:
                    user_text_parts.append(str(gc_text["text"]))

        if user_text_parts:
            openai_messages.append({"role": "user", "content": "\n".join(user_text_parts)})

    out: dict[str, Any] = {
        "model": upstream_model,
        "messages": openai_messages,
        "stream": stream,
    }
    if stream:
        out["stream_options"] = {"include_usage": True}

    inf = payload.get("inferenceConfig", {})
    if isinstance(inf, dict):
        if "maxTokens" in inf:
            out["max_tokens"] = inf["maxTokens"]
        if "temperature" in inf:
            out["temperature"] = inf["temperature"]
        if "topP" in inf:
            out["top_p"] = inf["topP"]
        if "stopSequences" in inf:
            out["stop"] = inf["stopSequences"]

    # Translate Bedrock outputConfig (Structured Outputs + reasoning effort)
    output_cfg = payload.get("outputConfig")
    if isinstance(output_cfg, dict):
        if isinstance(output_cfg.get("effort"), str):
            out["reasoning_effort"] = output_cfg["effort"]
        text_fmt = output_cfg.get("textFormat")
        if isinstance(text_fmt, dict) and text_fmt.get("type") == "json_schema":
            structure = text_fmt.get("structure") or {}
            js = structure.get("jsonSchema") if isinstance(structure, dict) else None
            if isinstance(js, dict):
                raw_schema = js.get("schema")
                parsed_schema: dict[str, Any] | None = None
                if isinstance(raw_schema, str):
                    try:
                        _check_json_depth(raw_schema)
                        decoded = json.loads(
                            raw_schema,
                            parse_constant=lambda tok: (_ for _ in ()).throw(
                                ValueError(f"Non-standard JSON constant: {tok!r}")
                            ),
                        )
                        if isinstance(decoded, dict):
                            parsed_schema = decoded
                    except (json.JSONDecodeError, ValueError, RecursionError):
                        parsed_schema = None
                elif isinstance(raw_schema, dict):
                    parsed_schema = raw_schema
                if parsed_schema is not None:
                    out["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": str(js.get("name") or "response"),
                            "schema": parsed_schema,
                            "strict": True,
                        },
                    }

    tool_cfg = payload.get("toolConfig")
    if isinstance(tool_cfg, dict):
        oai_tools: list[dict[str, Any]] = []
        for item in tool_cfg.get("tools", []):
            spec = item.get("toolSpec") if isinstance(item, dict) else None
            if not isinstance(spec, dict):
                continue
            input_schema = spec.get("inputSchema", {})
            parameters = input_schema.get("json", {"type": "object", "properties": {}})
            func_def: dict[str, Any] = {
                "name": spec["name"],
                "description": spec.get("description", ""),
                "parameters": parameters,
            }
            if "strict" in spec:
                func_def["strict"] = bool(spec["strict"])
            oai_tools.append({"type": "function", "function": func_def})
        if oai_tools:
            out["tools"] = oai_tools

        tc = tool_cfg.get("toolChoice")
        if isinstance(tc, dict):
            if "auto" in tc:
                out["tool_choice"] = "auto"
            elif "any" in tc:
                out["tool_choice"] = "required"
            elif "tool" in tc and isinstance(tc["tool"], dict) and tc["tool"].get("name"):
                out["tool_choice"] = {
                    "type": "function",
                    "function": {"name": tc["tool"]["name"]},
                }

    return out


def _build_usage(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cache_points: int = 0,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
) -> dict[str, int]:
    usage: dict[str, int] = {
        "inputTokens": prompt_tokens,
        "outputTokens": completion_tokens,
        "totalTokens": prompt_tokens + completion_tokens,
    }
    if cache_read_tokens is not None or cache_write_tokens is not None:
        usage["cacheReadInputTokens"] = int(cache_read_tokens or 0)
        usage["cacheWriteInputTokens"] = int(cache_write_tokens or 0)
    elif cache_points > 0:
        usage["cacheReadInputTokens"] = 0
        usage["cacheWriteInputTokens"] = prompt_tokens
    return usage


def openai_to_bedrock_response(
    openai_resp: dict[str, Any],
    *,
    latency_ms: int = 1,
    cache_points: int = 0,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
) -> dict[str, Any]:
    """Translate an OpenAI /v1/chat/completions JSON response into a Bedrock Converse response."""
    if not isinstance(openai_resp, dict):
        openai_resp = {}
    raw_choices = openai_resp.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    raw_message = first.get("message")
    message = raw_message if isinstance(raw_message, dict) else {}

    content_blocks: list[dict[str, Any]] = []

    reasoning_val = message.get("reasoning_content")
    if not isinstance(reasoning_val, str) or not reasoning_val.strip():
        alt_reasoning = message.get("reasoning")
        reasoning_val = (
            alt_reasoning if isinstance(alt_reasoning, str) and alt_reasoning.strip() else ""
        )
    reasoning = reasoning_val
    raw_text = str(message.get("content") or "")
    if not reasoning and "<think>" in raw_text:
        reasoning, raw_text = _split_think_tags(raw_text)

    if reasoning:
        content_blocks.append(
            {
                "reasoningContent": {
                    "reasoningText": {
                        "text": reasoning,
                        "signature": _make_reasoning_signature(reasoning),
                    }
                }
            }
        )

    if raw_text:
        content_blocks.append({"text": raw_text})

    raw_tcs = message.get("tool_calls")
    for tc in raw_tcs if isinstance(raw_tcs, list) else []:
        if not isinstance(tc, dict):
            continue
        raw_func = tc.get("function")
        func = raw_func if isinstance(raw_func, dict) else {}
        content_blocks.append(
            {
                "toolUse": {
                    "toolUseId": str(tc.get("id") or f"tooluse_{uuid.uuid4().hex[:12]}"),
                    "name": str(func.get("name") or ""),
                    "input": _parse_json_dict(func.get("arguments")),
                }
            }
        )

    if not content_blocks:
        content_blocks.append({"text": ""})

    raw_usage = openai_resp.get("usage")
    if not isinstance(raw_usage, dict):
        raw_usage = {}
    in_tok = _safe_int(raw_usage.get("prompt_tokens"), 0)
    out_tok = _safe_int(raw_usage.get("completion_tokens"), 0)

    stop_reason = _map_finish_reason(first.get("finish_reason"))
    if any("toolUse" in b for b in content_blocks) and stop_reason == "end_turn":
        stop_reason = "tool_use"

    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": content_blocks,
            }
        },
        "stopReason": stop_reason,
        "usage": _build_usage(
            in_tok,
            out_tok,
            cache_points=cache_points,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        ),
        "metrics": {"latencyMs": max(1, int(latency_ms))},
    }


async def iter_openai_sse_to_bedrock_events(
    sse_lines: AsyncIterator[str],
    *,
    cache_points: int = 0,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Convert an async stream of OpenAI SSE lines into Bedrock ConverseStream (event, payload) pairs."""
    start_ts = time.monotonic()
    yield ("messageStart", {"role": "assistant"})

    next_block_index = 0
    reasoning_block_index: int | None = None
    reasoning_acc: list[str] = []
    reasoning_pending_ws: list[str] = []
    text_block_index: int | None = None
    tool_block_indices: dict[int, int] = {}
    tool_block_ids: dict[int, str] = {}
    pending_tools: dict[int, dict[str, Any]] = {}
    next_synthetic_tc_idx = 0
    open_blocks: set[int] = set()

    stop_reason = "end_turn"
    prompt_tokens = 0
    completion_tokens = 0
    think_splitter = _StreamThinkSplitter()
    saw_explicit_reasoning = False

    def _close_reasoning_if_open() -> list[tuple[str, dict[str, Any]]]:
        nonlocal reasoning_block_index
        emitted: list[tuple[str, dict[str, Any]]] = []
        if reasoning_block_index is not None and reasoning_block_index in open_blocks:
            full_reasoning = "".join(reasoning_acc)
            emitted.append(
                (
                    "contentBlockDelta",
                    {
                        "contentBlockIndex": reasoning_block_index,
                        "delta": {
                            "reasoningContent": {
                                "signature": _make_reasoning_signature(full_reasoning)
                            }
                        },
                    },
                )
            )
            emitted.append(("contentBlockStop", {"contentBlockIndex": reasoning_block_index}))
            open_blocks.remove(reasoning_block_index)
            reasoning_block_index = None
            reasoning_acc.clear()
        reasoning_pending_ws.clear()
        return emitted

    def _close_text_if_open() -> list[tuple[str, dict[str, Any]]]:
        nonlocal text_block_index
        emitted: list[tuple[str, dict[str, Any]]] = []
        if text_block_index is not None and text_block_index in open_blocks:
            emitted.append(("contentBlockStop", {"contentBlockIndex": text_block_index}))
            open_blocks.remove(text_block_index)
            text_block_index = None
        return emitted

    def _flush_pending_tool(tc_idx: int) -> list[tuple[str, dict[str, Any]]]:
        nonlocal next_block_index
        emitted: list[tuple[str, dict[str, Any]]] = []
        pending = pending_tools.pop(tc_idx, None)
        if pending is None:
            return emitted
        emitted.extend(_close_reasoning_if_open())
        emitted.extend(_close_text_if_open())
        b_idx = next_block_index
        next_block_index += 1
        tool_id = str(pending["id"] or f"tooluse_{uuid.uuid4().hex[:12]}")
        tool_block_indices[tc_idx] = b_idx
        tool_block_ids[tc_idx] = tool_id
        open_blocks.add(b_idx)
        emitted.append(
            (
                "contentBlockStart",
                {
                    "contentBlockIndex": b_idx,
                    "start": {
                        "toolUse": {
                            "toolUseId": tool_id,
                            "name": str(pending["name"] or ""),
                        }
                    },
                },
            )
        )
        for arg_piece in pending["args"]:
            emitted.append(
                (
                    "contentBlockDelta",
                    {
                        "contentBlockIndex": b_idx,
                        "delta": {"toolUse": {"input": arg_piece}},
                    },
                )
            )
        return emitted

    def _emit_reasoning_piece(r_piece: str) -> list[tuple[str, dict[str, Any]]]:
        nonlocal reasoning_block_index, next_block_index
        emitted: list[tuple[str, dict[str, Any]]] = []
        if not r_piece:
            return emitted
        # Defer emitting reasoning block for leading/whitespace-only <think> content (sync parity)
        if reasoning_block_index is None and not r_piece.strip():
            reasoning_pending_ws.append(r_piece)
            return emitted
        emitted.extend(_close_text_if_open())
        if reasoning_block_index is None:
            reasoning_block_index = next_block_index
            next_block_index += 1
            open_blocks.add(reasoning_block_index)
            if reasoning_pending_ws:
                r_piece = "".join(reasoning_pending_ws) + r_piece
                reasoning_pending_ws.clear()

        reasoning_acc.append(r_piece)
        emitted.append(
            (
                "contentBlockDelta",
                {
                    "contentBlockIndex": reasoning_block_index,
                    "delta": {"reasoningContent": {"text": r_piece}},
                },
            )
        )
        return emitted

    def _emit_text_piece(t_piece: str) -> list[tuple[str, dict[str, Any]]]:
        nonlocal text_block_index, next_block_index
        emitted: list[tuple[str, dict[str, Any]]] = []
        if not t_piece:
            return emitted
        emitted.extend(_close_reasoning_if_open())
        if text_block_index is None:
            text_block_index = next_block_index
            next_block_index += 1
            open_blocks.add(text_block_index)

        emitted.append(
            (
                "contentBlockDelta",
                {"contentBlockIndex": text_block_index, "delta": {"text": t_piece}},
            )
        )
        return emitted

    async for raw_line in sse_lines:
        line = raw_line.strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[len("data:") :].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(
                data_str,
                parse_constant=lambda tok: (_ for _ in ()).throw(
                    ValueError(f"Non-standard JSON constant: {tok!r}")
                ),
            )
        except (json.JSONDecodeError, ValueError, RecursionError):
            continue
        if not isinstance(chunk, dict):
            continue

        if isinstance(chunk.get("usage"), dict):
            prompt_tokens = _safe_int(chunk["usage"].get("prompt_tokens"), prompt_tokens)
            completion_tokens = _safe_int(chunk["usage"].get("completion_tokens"), completion_tokens)

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason"):
            stop_reason = _map_finish_reason(choice["finish_reason"])

        delta = choice.get("delta")
        if not isinstance(delta, dict):
            delta = {}

        reasoning_delta = delta.get("reasoning_content")
        if not isinstance(reasoning_delta, str) or not reasoning_delta:
            alt_reasoning_delta = delta.get("reasoning")
            reasoning_delta = alt_reasoning_delta if isinstance(alt_reasoning_delta, str) else ""
        if reasoning_delta:
            if reasoning_delta.strip() and not saw_explicit_reasoning:
                # Flush any buffered partial <think> prefix before switching to explicit reasoning
                for is_r, piece in think_splitter.feed("", final=True):
                    if is_r:
                        for ev in _emit_reasoning_piece(piece):
                            yield ev
                    elif piece:
                        for ev in _emit_text_piece(piece):
                            yield ev
                saw_explicit_reasoning = True
            for ev in _emit_reasoning_piece(reasoning_delta):
                yield ev

        text_delta = delta.get("content")
        if text_delta:
            if saw_explicit_reasoning:
                for ev in _emit_text_piece(str(text_delta)):
                    yield ev
            else:
                for is_r, piece in think_splitter.feed(str(text_delta)):
                    if is_r:
                        for ev in _emit_reasoning_piece(piece):
                            yield ev
                    else:
                        if reasoning_acc and text_block_index is None:
                            piece = piece.lstrip("\n")
                        for ev in _emit_text_piece(piece):
                            yield ev

        raw_tool_calls = delta.get("tool_calls")
        if not isinstance(raw_tool_calls, list):
            raw_tool_calls = []
        for fallback_idx, tc_delta in enumerate(raw_tool_calls):
            if not isinstance(tc_delta, dict):
                continue
            raw_idx = tc_delta.get("index")
            if raw_idx is None:
                tc_id_cand = str(tc_delta["id"]) if tc_delta.get("id") else None
                if (
                    tc_id_cand
                    and fallback_idx in tool_block_ids
                    and tool_block_ids[fallback_idx] != tc_id_cand
                ):
                    while next_synthetic_tc_idx in tool_block_indices or next_synthetic_tc_idx in pending_tools:
                        next_synthetic_tc_idx += 1
                    tc_idx = next_synthetic_tc_idx
                else:
                    tc_idx = fallback_idx
            else:
                tc_idx = _safe_int(raw_idx, fallback_idx)
            func = tc_delta.get("function")
            if not isinstance(func, dict):
                func = {}
            arg_chunk = func.get("arguments")

            if tc_idx not in tool_block_indices:
                entry = pending_tools.setdefault(tc_idx, {"id": None, "name": None, "args": []})
                if tc_delta.get("id"):
                    entry["id"] = str(tc_delta["id"])
                if func.get("name"):
                    entry["name"] = str(func["name"])
                if arg_chunk:
                    entry["args"].append(str(arg_chunk))

                if entry["id"] and entry["name"]:
                    for ev in _flush_pending_tool(tc_idx):
                        yield ev
            else:
                b_idx = tool_block_indices[tc_idx]
                if arg_chunk:
                    yield (
                        "contentBlockDelta",
                        {
                            "contentBlockIndex": b_idx,
                            "delta": {"toolUse": {"input": str(arg_chunk)}},
                        },
                    )

    if not saw_explicit_reasoning:
        for is_r, piece in think_splitter.feed("", final=True):
            if is_r:
                for ev in _emit_reasoning_piece(piece):
                    yield ev
            elif piece:
                if reasoning_acc and text_block_index is None:
                    piece = piece.lstrip("\n")
                for ev in _emit_text_piece(piece):
                    yield ev

    for pending_idx in sorted(pending_tools):
        for ev in _flush_pending_tool(pending_idx):
            yield ev

    for ev in _close_reasoning_if_open():
        yield ev

    for b_idx in sorted(open_blocks):
        yield ("contentBlockStop", {"contentBlockIndex": b_idx})

    if next_block_index == 0:
        yield ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": ""}})
        yield ("contentBlockStop", {"contentBlockIndex": 0})
        next_block_index = 1

    if tool_block_indices and stop_reason == "end_turn":
        stop_reason = "tool_use"

    yield ("messageStop", {"stopReason": stop_reason})
    latency_ms = max(1, int((time.monotonic() - start_ts) * 1000))
    yield (
        "metadata",
        {
            "usage": _build_usage(
                prompt_tokens,
                completion_tokens,
                cache_points=cache_points,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
            ),
            "metrics": {"latencyMs": latency_ms},
        },
    )


def build_mock_response(
    reply_text: str,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_text: str | None = None,
    redacted_reasoning: bool = False,
    cache_points: int = 0,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    stop_reason_override: str | None = None,
    trace: dict[str, Any] | None = None,
    input_tokens: int = 12,
    latency_ms: int = 1,
) -> dict[str, Any]:
    """Build a deterministic sync Converse response without an upstream LLM."""
    content: list[dict[str, Any]] = []
    if redacted_reasoning:
        content.append(
            {"reasoningContent": {"redactedContent": _make_redacted_reasoning_b64()}}
        )
    elif reasoning_text:
        content.append(
            {
                "reasoningContent": {
                    "reasoningText": {
                        "text": reasoning_text,
                        "signature": _make_reasoning_signature(reasoning_text),
                    }
                }
            }
        )
    if reply_text:
        content.append({"text": reply_text})
    for idx, tc in enumerate(tool_calls or []):
        content.append(
            {
                "toolUse": {
                    "toolUseId": str(tc.get("toolUseId") or f"tooluse_mock_{idx}"),
                    "name": str(tc.get("name") or "mock_tool"),
                    "input": _parse_json_dict(tc.get("input", {})),
                }
            }
        )
    if not content:
        content.append({"text": ""})

    stop_reason = stop_reason_override or ("tool_use" if tool_calls else "end_turn")
    out_tokens = max(1, (len(reply_text) + len(reasoning_text or "")) // 4)
    resp: dict[str, Any] = {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": _build_usage(
            max(0, int(input_tokens)),
            out_tokens,
            cache_points=cache_points,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        ),
        "metrics": {"latencyMs": max(1, int(latency_ms))},
    }
    if trace:
        resp["trace"] = trace
    return resp


def build_mock_stream_events(
    reply_text: str,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning_text: str | None = None,
    redacted_reasoning: bool = False,
    cache_points: int = 0,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    stop_reason_override: str | None = None,
    trace: dict[str, Any] | None = None,
    chunk_size: int = 12,
    input_tokens: int = 12,
    latency_ms: int = 2,
) -> list[tuple[str, dict[str, Any]]]:
    """Build deterministic ConverseStream events (chunked for realistic streaming & chaos tests)."""
    events: list[tuple[str, dict[str, Any]]] = [("messageStart", {"role": "assistant"})]
    block_idx = 0

    if redacted_reasoning:
        events.append(
            (
                "contentBlockDelta",
                {
                    "contentBlockIndex": block_idx,
                    "delta": {
                        "reasoningContent": {"redactedContent": _make_redacted_reasoning_b64()}
                    },
                },
            )
        )
        events.append(("contentBlockStop", {"contentBlockIndex": block_idx}))
        block_idx += 1
    elif reasoning_text:
        for start in range(0, len(reasoning_text), max(1, chunk_size)):
            piece = reasoning_text[start : start + chunk_size]
            events.append(
                (
                    "contentBlockDelta",
                    {
                        "contentBlockIndex": block_idx,
                        "delta": {"reasoningContent": {"text": piece}},
                    },
                )
            )
        events.append(
            (
                "contentBlockDelta",
                {
                    "contentBlockIndex": block_idx,
                    "delta": {
                        "reasoningContent": {
                            "signature": _make_reasoning_signature(reasoning_text)
                        }
                    },
                },
            )
        )
        events.append(("contentBlockStop", {"contentBlockIndex": block_idx}))
        block_idx += 1

    if reply_text:
        for start in range(0, len(reply_text), max(1, chunk_size)):
            piece = reply_text[start : start + chunk_size]
            events.append(
                ("contentBlockDelta", {"contentBlockIndex": block_idx, "delta": {"text": piece}})
            )
        events.append(("contentBlockStop", {"contentBlockIndex": block_idx}))
        block_idx += 1
    elif not tool_calls and not reasoning_text and not redacted_reasoning:
        events.append(("contentBlockDelta", {"contentBlockIndex": block_idx, "delta": {"text": ""}}))
        events.append(("contentBlockStop", {"contentBlockIndex": block_idx}))
        block_idx += 1

    for idx, tc in enumerate(tool_calls or []):
        tu_id = str(tc.get("toolUseId") or f"tooluse_mock_{idx}")
        name = str(tc.get("name") or "mock_tool")
        input_json = json.dumps(_parse_json_dict(tc.get("input", {})), separators=(",", ":"))
        events.append(
            (
                "contentBlockStart",
                {
                    "contentBlockIndex": block_idx,
                    "start": {"toolUse": {"toolUseId": tu_id, "name": name}},
                },
            )
        )
        for start in range(0, len(input_json), max(1, chunk_size)):
            events.append(
                (
                    "contentBlockDelta",
                    {
                        "contentBlockIndex": block_idx,
                        "delta": {"toolUse": {"input": input_json[start : start + chunk_size]}},
                    },
                )
            )
        events.append(("contentBlockStop", {"contentBlockIndex": block_idx}))
        block_idx += 1

    stop_reason = stop_reason_override or ("tool_use" if tool_calls else "end_turn")
    events.append(("messageStop", {"stopReason": stop_reason}))
    out_tokens = max(1, (len(reply_text) + len(reasoning_text or "")) // 4)
    metadata_payload: dict[str, Any] = {
        "usage": _build_usage(
            max(0, int(input_tokens)),
            out_tokens,
            cache_points=cache_points,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        ),
        "metrics": {"latencyMs": max(1, int(latency_ms))},
    }
    if trace:
        metadata_payload["trace"] = trace
    events.append(("metadata", metadata_payload))
    return events
