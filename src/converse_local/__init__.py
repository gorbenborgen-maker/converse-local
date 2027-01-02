"""converse-local: local AWS Bedrock Converse & ConverseStream emulator."""

from .cache_audit import CacheAuditor, CacheTurnOutcome
from .cassette import (
    CassetteCorruptError,
    CassetteMissError,
    CassetteStore,
    rechunk_stream_events,
)
from .chaos import ChaosController
from .config import ChaosRule, RouteConfig, ServerConfig, load_config
from .eventstream import (
    EventStreamChecksumError,
    EventStreamError,
    EventStreamFrame,
    decode_frames,
    encode_event,
    encode_exception,
    encode_frame,
)
from .guardrails import GuardrailEvaluation, GuardrailPolicy, evaluate_guardrail
from .pytest_plugin import ConverseLocalServer
from .server import create_app
from .validator import BedrockValidationError, validate_converse_request

__version__ = "0.3.8"

__all__ = [
    "BedrockValidationError",
    "CacheAuditor",
    "CacheTurnOutcome",
    "CassetteCorruptError",
    "CassetteMissError",
    "CassetteStore",
    "ChaosController",
    "ChaosRule",
    "ConverseLocalServer",
    "EventStreamChecksumError",
    "EventStreamError",
    "EventStreamFrame",
    "GuardrailEvaluation",
    "GuardrailPolicy",
    "RouteConfig",
    "ServerConfig",
    "__version__",
    "create_app",
    "decode_frames",
    "encode_event",
    "encode_exception",
    "encode_frame",
    "evaluate_guardrail",
    "load_config",
    "rechunk_stream_events",
    "validate_converse_request",
]
