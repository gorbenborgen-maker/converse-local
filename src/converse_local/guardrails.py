"""Deterministic local AWS Bedrock Guardrails simulator (ApplyGuardrail + inline guardrailConfig)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

DEFAULT_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "US_SOCIAL_SECURITY_NUMBER": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "AWS_ACCESS_KEY": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
}

_MAX_PATTERN_LENGTH = 512
_MAX_SCAN_CHARS = 200_000
_OUTER_QUANTIFIER_RE = re.compile(r"^(?:[+*]|\{(?:[2-9]|\d{2,})\}|\{\d+,\d*\})")
_BACKREFERENCE_RE = re.compile(r"(?<!\\)(?:\\\\)*(?:\\[1-9]|\(\?P=)")


def _has_redos_quantifier(pattern: str) -> bool:
    """Detect nested quantifiers, quantified alternations, and polynomial ReDoS chains."""
    # Stack entries: [has_inner_quantifier_or_alternation]
    stack: list[bool] = []
    in_char_class = False
    class_start = -1
    unbounded_quantifiers = 0
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_char_class:
            # Leading ']' right after '[' or '[^' is a literal in Python re
            if ch == "]" and not (
                i == class_start + 1
                or (i == class_start + 2 and pattern[class_start + 1] == "^")
            ):
                in_char_class = False
            i += 1
            continue
        if ch == "[":
            in_char_class = True
            class_start = i
            i += 1
            continue
        if ch == "(" and pattern[i : i + 3] == "(?#":
            # Skip inline regex comment (?#...) so ')' inside comment does not corrupt stack
            end_comment = pattern.find(")", i + 3)
            if end_comment == -1:
                break
            i = end_comment + 1
            continue
        if ch == "(":
            stack.append(False)
            i += 1
            continue
        if ch == ")":
            inner_risky = stack.pop() if stack else False
            has_outer = bool(_OUTER_QUANTIFIER_RE.match(pattern[i + 1 :]))
            if inner_risky and has_outer:
                return True
            if stack and (inner_risky or has_outer):
                stack[-1] = True
            i += 1
            continue
        if ch in ("+", "*"):
            unbounded_quantifiers += 1
            if unbounded_quantifiers >= 3:
                return True
            if stack:
                stack[-1] = True
        elif ch == "|" and stack:
            stack[-1] = True
        elif ch == "{":
            m_q = _OUTER_QUANTIFIER_RE.match(pattern[i:])
            if m_q:
                if "," in m_q.group(0) and m_q.group(0).endswith(",}"):
                    unbounded_quantifiers += 1
                    if unbounded_quantifiers >= 3:
                        return True
                if stack:
                    stack[-1] = True
        i += 1
    return False


def _compile_safe_pattern(pattern: str) -> re.Pattern[str]:
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Guardrail regex pattern must be a non-empty string.")
    if len(pattern) > _MAX_PATTERN_LENGTH:
        raise ValueError(
            f"Guardrail regex pattern exceeds maximum length of {_MAX_PATTERN_LENGTH} chars."
        )
    if _BACKREFERENCE_RE.search(pattern):
        raise ValueError(
            f"Guardrail regex pattern {pattern!r} contains backreferences (potential ReDoS)."
        )
    if _has_redos_quantifier(pattern):
        raise ValueError(
            f"Guardrail regex pattern {pattern!r} contains nested quantifiers or quantified alternation (potential ReDoS)."
        )
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid guardrail regex pattern {pattern!r}: {exc}") from exc


@dataclass
class GuardrailPolicy:
    """Local deterministic guardrail policy for CI and offline testing."""

    blocked_terms: list[str] = field(default_factory=list)
    blocked_patterns: list[str] = field(default_factory=list)
    block_pii: bool = False
    blocked_message: str = "Sorry, the model cannot answer this question."
    _compiled_patterns: list[re.Pattern[str]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self._compiled_patterns = [_compile_safe_pattern(p) for p in self.blocked_patterns]


@dataclass
class GuardrailEvaluation:
    intervened: bool
    action: str  # "GUARDRAIL_INTERVENED" or "NONE"
    matched_filters: list[dict[str, Any]]
    output_text: str | None = None

    def _build_assessment(self) -> dict[str, Any]:
        assessment: dict[str, Any] = {}
        custom_words = [
            {"match": m["match"], "action": "BLOCKED"}
            for m in self.matched_filters
            if m["kind"] == "word"
        ]
        if custom_words:
            assessment["wordPolicy"] = {"customWords": custom_words}

        sensitive: dict[str, Any] = {}
        pii_entities = [
            {"type": m["name"], "match": m["match"], "action": "BLOCKED"}
            for m in self.matched_filters
            if m["kind"] == "pii"
        ]
        if pii_entities:
            sensitive["piiEntities"] = pii_entities

        regexes = [
            {"name": m["name"], "match": m["match"], "action": "BLOCKED"}
            for m in self.matched_filters
            if m["kind"] == "regex"
        ]
        if regexes:
            sensitive["regexes"] = regexes

        if sensitive:
            assessment["sensitiveInformationPolicy"] = sensitive
        return assessment

    def to_apply_response(self, *, text_units: int = 1) -> dict[str, Any]:
        """Format as AWS Bedrock Runtime ApplyGuardrail JSON response."""
        outputs = [{"text": self.output_text}] if self.intervened and self.output_text else []
        assessment = self._build_assessment()
        assessments: list[dict[str, Any]] = [assessment] if assessment else []
        return {
            "usage": {
                "topicPolicyUnits": 0,
                "contentPolicyUnits": 0,
                "wordPolicyUnits": max(1, text_units),
                "sensitiveInformationPolicyUnits": max(1, text_units),
                "sensitiveInformationPolicyFreeUnits": 0,
                "contextualGroundingPolicyUnits": 0,
            },
            "action": self.action,
            "outputs": outputs,
            "assessments": assessments,
        }

    def to_converse_trace(self, source: str = "INPUT") -> dict[str, Any]:
        """Format as Bedrock Converse trace.guardrail payload."""
        key = "inputAssessment" if source == "INPUT" else "outputAssessments"
        assessment = self._build_assessment()
        return {
            "guardrail": {
                key: {"local": assessment} if source == "INPUT" else {"local": [assessment]}
            }
        }


def extract_guardrail_texts_from_converse(payload: dict[str, Any]) -> tuple[list[str], bool]:
    """Extract texts to guard from a Converse payload.

    Returns (texts, used_selective_blocks).
    If any message contains explicit `guardContent` blocks, only those blocks are inspected
    (matching Bedrock selective guarding). Otherwise, all user text blocks are inspected.
    """
    selective_texts: list[str] = []
    all_user_texts: list[str] = []
    saw_guard_content = False

    for msg in payload.get("messages", []):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        for block in msg.get("content", []):
            if not isinstance(block, dict):
                continue
            if "guardContent" in block and isinstance(block["guardContent"], dict):
                saw_guard_content = True
                gc_text = block["guardContent"].get("text")
                if isinstance(gc_text, dict) and "text" in gc_text:
                    selective_texts.append(str(gc_text["text"]))
            elif role == "user" and "text" in block:
                all_user_texts.append(str(block["text"]))

    if saw_guard_content:
        return selective_texts, True
    return all_user_texts, False


def extract_texts_from_apply_request(payload: dict[str, Any]) -> list[str]:
    """Extract text strings from an ApplyGuardrail request body."""
    texts: list[str] = []
    for item in payload.get("content", []):
        if isinstance(item, dict):
            text_obj = item.get("text")
            if isinstance(text_obj, dict) and "text" in text_obj:
                texts.append(str(text_obj["text"]))
    return texts


def _iter_scan_windows(
    text: str, *, chunk_size: int = _MAX_SCAN_CHARS, overlap: int = 1024
):
    if len(text) <= chunk_size:
        yield text
        return
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        yield text[start : start + chunk_size]


def evaluate_guardrail(texts: list[str], policy: GuardrailPolicy) -> GuardrailEvaluation:
    """Evaluate texts deterministically against a local GuardrailPolicy across full text."""
    combined = "\n".join(texts)
    max_term_len = max((len(t) for t in policy.blocked_terms if t), default=0)
    dyn_overlap = min(_MAX_SCAN_CHARS // 2, max(1024, max_term_len))
    matches: list[dict[str, Any]] = []

    for term in policy.blocked_terms:
        if not term:
            continue
        t_low = term.lower()
        if any(t_low in w.lower() for w in _iter_scan_windows(combined, overlap=dyn_overlap)):
            matches.append({"kind": "word", "name": "blocked_term", "match": term})

    compiled = (
        policy._compiled_patterns
        if len(policy._compiled_patterns) == len(policy.blocked_patterns)
        else [_compile_safe_pattern(p) for p in policy.blocked_patterns]
    )
    for idx, regex in enumerate(compiled):
        for w in _iter_scan_windows(combined):
            m = regex.search(w)
            if m:
                matches.append({"kind": "regex", "name": f"pattern_{idx}", "match": m.group(0)})
                break

    if policy.block_pii:
        for pii_name, regex in DEFAULT_PII_PATTERNS.items():
            for w in _iter_scan_windows(combined):
                m = regex.search(w)
                if m:
                    matches.append({"kind": "pii", "name": pii_name, "match": m.group(0)})
                    break

    if matches:
        return GuardrailEvaluation(
            intervened=True,
            action="GUARDRAIL_INTERVENED",
            matched_filters=matches,
            output_text=policy.blocked_message,
        )
    return GuardrailEvaluation(intervened=False, action="NONE", matched_filters=[])
