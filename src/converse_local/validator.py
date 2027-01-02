"""AWS Bedrock Converse request validator (--strict-aws) and token counter."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

_UNSUPPORTED_STRICT_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "patternProperties",
        "minProperties",
        "maxProperties",
        "dependentRequired",
        "dependentSchemas",
        "unevaluatedProperties",
        "not",
        "if",
        "then",
        "else",
    }
)
_VALID_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high", "max"})
_VALID_STREAM_PROCESSING_MODES: frozenset[str] = frozenset({"sync", "async"})
_REASONING_MODEL_HINTS: tuple[str, ...] = (
    "r1",
    "glm-5",
    "opus-4",
    "sonnet-4",
    "sonnet-5",
    "opus-5",
    "thinking",
)


class BedrockValidationError(ValueError):
    """Raised when a Converse request violates AWS Bedrock runtime constraints."""


@dataclass
class ValidationResult:
    warnings: list[str] = field(default_factory=list)
    cache_points: int = 0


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


def estimate_tokens(obj: Any) -> int:
    """Rough deterministic token estimator (~4 chars/token) for offline checks and CountTokens."""
    if obj is None:
        return 0
    if isinstance(obj, str):
        text = obj
    else:
        try:
            text = json.dumps(obj, ensure_ascii=False)
        except (RecursionError, ValueError, TypeError):
            return 1
    return max(1, len(text) // 4) if text else 0


def estimate_converse_input_tokens(payload: dict[str, Any]) -> int:
    """Estimate total input tokens across toolConfig, system, and messages."""
    total = 0
    if "toolConfig" in payload:
        total += estimate_tokens(payload["toolConfig"])
    if "system" in payload:
        total += estimate_tokens(payload["system"])
    if "messages" in payload:
        total += estimate_tokens(payload["messages"])
    return max(1, total)


def _min_cache_tokens_for_model(model_id: str) -> int:
    lowered = unquote(model_id).lower()
    if "opus" in lowered:
        return 4096
    return 1024


def _validate_strict_json_schema(
    schema: Any,
    *,
    path: str,
    strict: bool,
    warnings: list[str],
    _depth: int = 0,
    _seen_ids: set[int] | None = None,
) -> None:
    """Validate JSON Schema subset required by Bedrock Structured Outputs and strict tool use."""
    if not isinstance(schema, dict):
        return
    if _seen_ids is None:
        _seen_ids = set()
    obj_id = id(schema)
    if obj_id in _seen_ids:
        msg = f"Cyclic JSON Schema detected at {path}."
        if strict:
            raise BedrockValidationError(f"ValidationException: {msg}")
        warnings.append(msg)
        return
    if _depth > 32:
        msg = f"JSON Schema nesting exceeds depth 32 at {path}."
        if strict:
            raise BedrockValidationError(f"ValidationException: {msg}")
        warnings.append(msg)
        return
    _seen_ids.add(obj_id)
    try:
        _validate_strict_json_schema_inner(
            schema, path=path, strict=strict, warnings=warnings, _depth=_depth, _seen_ids=_seen_ids
        )
    finally:
        _seen_ids.discard(obj_id)


def _validate_strict_json_schema_inner(
    schema: dict[str, Any],
    *,
    path: str,
    strict: bool,
    warnings: list[str],
    _depth: int,
    _seen_ids: set[int],
) -> None:

    for bad_key in sorted(_UNSUPPORTED_STRICT_SCHEMA_KEYS.intersection(schema.keys())):
        msg = (
            f"Unsupported JSON Schema keyword {bad_key!r} at {path} "
            "(Bedrock strict structured outputs/tools reject this keyword)."
        )
        if strict:
            raise BedrockValidationError(f"ValidationException: {msg}")
        warnings.append(msg)

    schema_type = schema.get("type")
    is_object = (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
        or "properties" in schema
    )
    if is_object and schema.get("additionalProperties") is not False:
        msg = (
            f"Object schema at {path} must set 'additionalProperties': false "
            "for Bedrock strict structured outputs / toolSpec.strict."
        )
        if strict:
            raise BedrockValidationError(f"ValidationException: {msg}")
        warnings.append(msg)

    props = schema.get("properties")
    if isinstance(props, dict):
        for prop_name, prop_schema in props.items():
            _validate_strict_json_schema(
                prop_schema,
                path=f"{path}.properties.{prop_name}",
                strict=strict,
                warnings=warnings,
                _depth=_depth + 1,
                    _seen_ids=_seen_ids,
            )

    items = schema.get("items")
    if isinstance(items, dict):
        _validate_strict_json_schema(
            items, path=f"{path}.items", strict=strict, warnings=warnings, _depth=_depth + 1, _seen_ids=_seen_ids
        )
    elif isinstance(items, list):
        for idx, sub in enumerate(items):
            _validate_strict_json_schema(
                sub, path=f"{path}.items[{idx}]", strict=strict, warnings=warnings, _depth=_depth + 1, _seen_ids=_seen_ids
            )

    for combinator in ("anyOf", "oneOf", "allOf", "prefixItems"):
        branches = schema.get(combinator)
        if isinstance(branches, list):
            for idx, sub in enumerate(branches):
                _validate_strict_json_schema(
                    sub,
                    path=f"{path}.{combinator}[{idx}]",
                    strict=strict,
                    warnings=warnings,
                    _depth=_depth + 1,
                    _seen_ids=_seen_ids,
                )

    for defs_key in ("$defs", "definitions"):
        defs = schema.get(defs_key)
        if isinstance(defs, dict):
            for def_name, def_schema in defs.items():
                _validate_strict_json_schema(
                    def_schema,
                    path=f"{path}.{defs_key}.{def_name}",
                    strict=strict,
                    warnings=warnings,
                    _depth=_depth + 1,
                    _seen_ids=_seen_ids,
                )


def _validate_output_config(
    output_config: Any,
    *,
    decoded_model: str,
    lowered_model: str,
    strict: bool,
    warnings: list[str],
) -> None:
    """Validate Bedrock Converse outputConfig (textFormat + effort)."""
    if output_config is None:
        if any(hint in lowered_model for hint in _REASONING_MODEL_HINTS):
            warnings.append(
                f"Model {decoded_model!r} looks like a reasoning model, but outputConfig.effort "
                "is not set (Bedrock falls back to provider default effort)."
            )
        return

    if not isinstance(output_config, dict):
        raise BedrockValidationError("ValidationException: 'outputConfig' must be an object.")

    effort = output_config.get("effort")
    if effort is not None:
        if not isinstance(effort, str) or effort not in _VALID_EFFORT_LEVELS:
            raise BedrockValidationError(
                f"ValidationException: outputConfig.effort must be one of "
                f"{sorted(_VALID_EFFORT_LEVELS)}, got {effort!r}."
            )
    elif any(hint in lowered_model for hint in _REASONING_MODEL_HINTS):
        warnings.append(
            f"Model {decoded_model!r} looks like a reasoning model, but outputConfig.effort "
            "is not set (Bedrock falls back to provider default effort)."
        )

    text_format = output_config.get("textFormat")
    if text_format is not None:
        if not isinstance(text_format, dict):
            raise BedrockValidationError(
                "ValidationException: 'outputConfig.textFormat' must be an object."
            )
        fmt_type = text_format.get("type")
        if fmt_type != "json_schema":
            raise BedrockValidationError(
                f"ValidationException: outputConfig.textFormat.type must be 'json_schema', got {fmt_type!r}."
            )
        structure = text_format.get("structure")
        if not isinstance(structure, dict) or not isinstance(structure.get("jsonSchema"), dict):
            raise BedrockValidationError(
                "ValidationException: outputConfig.textFormat.structure.jsonSchema is required."
            )
        js = structure["jsonSchema"]
        raw_schema = js.get("schema")
        if isinstance(raw_schema, str):
            try:
                _check_json_depth(raw_schema)
                parsed_schema = json.loads(
                    raw_schema,
                    parse_constant=lambda tok: (_ for _ in ()).throw(
                        ValueError(f"Non-standard JSON constant not allowed: {tok!r}")
                    ),
                )
            except (json.JSONDecodeError, RecursionError, ValueError) as exc:
                raise BedrockValidationError(
                    f"ValidationException: outputConfig.textFormat.structure.jsonSchema.schema "
                    f"is not valid JSON: {exc}."
                ) from exc
        elif isinstance(raw_schema, dict):
            parsed_schema = raw_schema
        else:
            raise BedrockValidationError(
                "ValidationException: outputConfig.textFormat.structure.jsonSchema.schema "
                "must be a JSON string or object."
            )
        if not isinstance(parsed_schema, dict):
            raise BedrockValidationError(
                "ValidationException: outputConfig.textFormat.structure.jsonSchema.schema "
                "must decode to a JSON object."
            )
        _validate_strict_json_schema(
            parsed_schema,
            path="outputConfig.textFormat.structure.jsonSchema.schema",
            strict=strict,
            warnings=warnings,
        )


def validate_converse_request(
    model_id: str, payload: dict[str, Any], *, strict: bool = False
) -> ValidationResult:
    """Validate Bedrock Converse/ConverseStream payload structure and AWS quirks.

    Always checks basic required structure (`messages`, `outputConfig`, `guardrailConfig`).
    When `strict=True`, enforces documented Bedrock runtime traps:
      - Amazon Nova rejects `cachePoint` inside `toolConfig.tools`
      - `cachePoint` below minimum token threshold (1024 Sonnet/Haiku, 4096 Opus)
      - Strict `toolUse`/`toolResult` turn pairing (role, uniqueness, immediate next-turn coverage)
      - Bedrock strict JSON Schema rules (`additionalProperties: false`, unsupported keywords)
        on `outputConfig.textFormat` and `toolSpec.strict: true`
      - `reasoningContent` Smithy tagged union and missing `signature` in assistant history
      - Warns when `guardrailConfig` is set on multi-turn history without `guardContent` scoping
    """
    decoded_model = unquote(model_id)
    lowered_model = decoded_model.lower()
    result = ValidationResult()

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BedrockValidationError("ValidationException: 'messages' must be a non-empty list.")

    # Validate outputConfig (Structured Outputs + reasoning effort)
    _validate_output_config(
        payload.get("outputConfig"),
        decoded_model=decoded_model,
        lowered_model=lowered_model,
        strict=strict,
        warnings=result.warnings,
    )

    # Validate guardrailConfig.streamProcessingMode if provided
    guardrail_cfg = payload.get("guardrailConfig")
    if guardrail_cfg is not None:
        if not isinstance(guardrail_cfg, dict):
            raise BedrockValidationError(
                "ValidationException: 'guardrailConfig' must be an object."
            )
        sp_mode = guardrail_cfg.get("streamProcessingMode")
        if sp_mode is not None and (
            not isinstance(sp_mode, str) or sp_mode not in _VALID_STREAM_PROCESSING_MODES
        ):
            raise BedrockValidationError(
                f"ValidationException: guardrailConfig.streamProcessingMode must be one of "
                f"{sorted(_VALID_STREAM_PROCESSING_MODES)}, got {sp_mode!r}."
            )

    tool_config = payload.get("toolConfig")
    prefix_tokens = 0

    if isinstance(tool_config, dict):
        tools = tool_config.get("tools", [])
        if not isinstance(tools, list):
            raise BedrockValidationError("ValidationException: 'toolConfig.tools' must be a list.")
        for idx, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise BedrockValidationError(
                    f"ValidationException: toolConfig.tools[{idx}] must be an object."
                )
            if "cachePoint" in tool:
                result.cache_points += 1
                if "nova" in lowered_model:
                    msg = (
                        "cachePoint is not supported inside toolConfig.tools "
                        f"for Amazon Nova model {decoded_model!r}."
                    )
                    if strict:
                        raise BedrockValidationError(msg)
                    result.warnings.append(msg)
                min_tokens = _min_cache_tokens_for_model(decoded_model)
                if prefix_tokens < min_tokens:
                    msg = (
                        f"cachePoint in toolConfig.tools[{idx}] has ~{prefix_tokens} prefix tokens "
                        f"(minimum {min_tokens} required for {decoded_model!r})."
                    )
                    if strict:
                        raise BedrockValidationError(msg)
                    result.warnings.append(msg)
            elif "toolSpec" in tool:
                spec = tool["toolSpec"]
                if (
                not isinstance(spec, dict)
                or not isinstance(spec.get("name"), str)
                or not spec["name"].strip()
            ):
                    raise BedrockValidationError(
                        f"ValidationException: toolConfig.tools[{idx}].toolSpec.name is required."
                    )
                if "strict" in spec and not isinstance(spec["strict"], bool):
                    msg = (
                        f"toolConfig.tools[{idx}].toolSpec.strict must be a boolean, "
                        f"got {type(spec['strict']).__name__}."
                    )
                    if strict:
                        raise BedrockValidationError(f"ValidationException: {msg}")
                    result.warnings.append(msg)
                if spec.get("strict") is True:
                    input_schema = spec.get("inputSchema")
                    schema_obj = input_schema.get("json") if isinstance(input_schema, dict) else None
                    if not isinstance(schema_obj, dict):
                        raise BedrockValidationError(
                            f"ValidationException: toolConfig.tools[{idx}].toolSpec.inputSchema.json "
                            "must be an object when strict=true."
                        )
                    _validate_strict_json_schema(
                        schema_obj,
                        path=f"toolConfig.tools[{idx}].toolSpec.inputSchema.json",
                        strict=strict,
                        warnings=result.warnings,
                    )
                prefix_tokens += estimate_tokens(spec)

    system_blocks = payload.get("system", [])
    if system_blocks:
        if not isinstance(system_blocks, list):
            raise BedrockValidationError("ValidationException: 'system' must be a list.")
        for idx, block in enumerate(system_blocks):
            if not isinstance(block, dict):
                raise BedrockValidationError(
                    f"ValidationException: system[{idx}] must be an object."
                )
            if "cachePoint" in block:
                result.cache_points += 1
                min_tokens = _min_cache_tokens_for_model(decoded_model)
                if prefix_tokens < min_tokens:
                    msg = (
                        f"cachePoint in system[{idx}] has ~{prefix_tokens} prefix tokens "
                        f"(minimum {min_tokens} required for {decoded_model!r})."
                    )
                    if strict:
                        raise BedrockValidationError(msg)
                    result.warnings.append(msg)
            else:
                prefix_tokens += estimate_tokens(block)

    all_tool_use_ids: set[str] = set()
    pending_tool_use_ids: set[str] = set()
    has_guard_content = False

    for m_idx, msg_obj in enumerate(messages):
        if not isinstance(msg_obj, dict):
            raise BedrockValidationError(f"ValidationException: messages[{m_idx}] must be an object.")
        role = msg_obj.get("role")
        if role not in ("user", "assistant"):
            raise BedrockValidationError(
                f"ValidationException: messages[{m_idx}].role must be 'user' or 'assistant', got {role!r}."
            )
        content = msg_obj.get("content")
        if not isinstance(content, list) or not content:
            raise BedrockValidationError(
                f"ValidationException: messages[{m_idx}].content must be a non-empty list."
            )

        if strict and pending_tool_use_ids and role != "user":
            raise BedrockValidationError(
                f"ValidationException: messages[{m_idx - 1}] has unanswered toolUse IDs "
                f"{sorted(pending_tool_use_ids)}; next turn must be 'user' with matching toolResult."
            )

        turn_tool_use_ids: set[str] = set()
        answered_in_turn: set[str] = set()

        for c_idx, block in enumerate(content):
            if not isinstance(block, dict):
                raise BedrockValidationError(
                    f"ValidationException: messages[{m_idx}].content[{c_idx}] must be an object."
                )
            if isinstance(block.get("guardContent"), dict):
                has_guard_content = True
            if "cachePoint" in block:
                result.cache_points += 1
                min_tokens = _min_cache_tokens_for_model(decoded_model)
                if prefix_tokens < min_tokens:
                    msg = (
                        f"cachePoint in messages[{m_idx}].content[{c_idx}] has ~{prefix_tokens} "
                        f"prefix tokens (minimum {min_tokens} required for {decoded_model!r})."
                    )
                    if strict:
                        raise BedrockValidationError(msg)
                    result.warnings.append(msg)
                continue

            if "reasoningContent" in block:
                rc = block["reasoningContent"]
                if not isinstance(rc, dict):
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].reasoningContent "
                        "must be an object."
                    )
                has_rt = "reasoningText" in rc
                has_redacted = "redactedContent" in rc
                if has_rt == has_redacted:
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].reasoningContent "
                        "must contain exactly one of 'reasoningText' or 'redactedContent'."
                    )
                if has_rt:
                    rt = rc["reasoningText"]
                    if not isinstance(rt, dict) or not isinstance(rt.get("text"), str):
                        raise BedrockValidationError(
                            f"ValidationException: messages[{m_idx}].content[{c_idx}]"
                            ".reasoningContent.reasoningText.text must be a string."
                        )
                    sig = rt.get("signature")
                    if role == "assistant" and (not isinstance(sig, str) or not sig.strip()):
                        msg = (
                            f"messages[{m_idx}].content[{c_idx}].reasoningContent.reasoningText "
                            "is missing 'signature' (Bedrock rejects unsigned assistant reasoning "
                            "blocks on multi-turn tool-use replay)."
                        )
                        if strict:
                            raise BedrockValidationError(f"ValidationException: {msg}")
                        result.warnings.append(msg)

            if "toolUse" in block:
                tu = block["toolUse"]
                if not isinstance(tu, dict):
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].toolUse must be an object."
                    )
                tu_id = tu.get("toolUseId")
                if not isinstance(tu_id, str) or not tu_id.strip():
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].toolUse.toolUseId must be a non-empty string."
                    )
                tu_id_str = tu_id
                if strict:
                    if role != "assistant":
                        raise BedrockValidationError(
                            f"ValidationException: messages[{m_idx}].content[{c_idx}].toolUse "
                            "is only allowed in 'assistant' messages."
                        )
                    if tu_id_str in all_tool_use_ids:
                        raise BedrockValidationError(
                            f"ValidationException: duplicate toolUseId {tu_id_str!r} "
                            f"at messages[{m_idx}].content[{c_idx}]."
                        )
                all_tool_use_ids.add(tu_id_str)
                turn_tool_use_ids.add(tu_id_str)

            if "toolResult" in block:
                tr = block["toolResult"]
                if not isinstance(tr, dict):
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].toolResult must be an object."
                    )
                tr_id = tr.get("toolUseId")
                if not isinstance(tr_id, str) or not tr_id.strip():
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].toolResult.toolUseId must be a non-empty string."
                    )
                if "status" in tr and tr["status"] not in ("success", "error"):
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].toolResult.status "
                        f"must be 'success' or 'error', got {tr['status']!r}."
                    )
                if "content" in tr and not isinstance(tr["content"], list):
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}].content[{c_idx}].toolResult.content "
                        "must be a list."
                    )
                tr_id_str = str(tr_id)
                if strict:
                    if role != "user":
                        raise BedrockValidationError(
                            f"ValidationException: messages[{m_idx}].content[{c_idx}].toolResult "
                            "is only allowed in 'user' messages."
                        )
                    if tr_id_str in answered_in_turn:
                        raise BedrockValidationError(
                            f"ValidationException: duplicate toolResult for toolUseId {tr_id_str!r} "
                            f"at messages[{m_idx}].content[{c_idx}]."
                        )
                    if tr_id_str not in pending_tool_use_ids:
                        if tr_id_str not in all_tool_use_ids:
                            raise BedrockValidationError(
                                f"toolResult references unknown toolUseId {tr_id!r} "
                                "(no preceding assistant toolUse with that ID)."
                            )
                        raise BedrockValidationError(
                            f"ValidationException: toolResult for toolUseId {tr_id!r} does not "
                            "match the immediately preceding assistant turn's pending toolUse IDs."
                        )
                    answered_in_turn.add(tr_id_str)

            prefix_tokens += estimate_tokens(block)

        if role == "user":
            if strict and pending_tool_use_ids:
                missing = pending_tool_use_ids - answered_in_turn
                if missing:
                    raise BedrockValidationError(
                        f"ValidationException: messages[{m_idx}] is missing toolResult for "
                        f"preceding toolUse IDs: {sorted(missing)}."
                    )
            pending_tool_use_ids.clear()
        else:
            pending_tool_use_ids = turn_tool_use_ids

    if pending_tool_use_ids:
        msg = (
            f"ValidationException: final assistant turn has unanswered toolUse IDs: "
            f"{sorted(pending_tool_use_ids)}."
        )
        if strict:
            raise BedrockValidationError(msg)
        result.warnings.append(msg)

    if isinstance(guardrail_cfg, dict) and len(messages) > 2 and not has_guard_content:
        result.warnings.append(
            "guardrailConfig attached to multi-turn history without selective guardContent blocks "
            "(full history is billed against Bedrock Guardrails RPS/TUP quota)."
        )

    return result
