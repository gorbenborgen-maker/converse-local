"""Command-line interface for converse-local."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import httpx
import uvicorn

from .chaos import parse_inject_spec
from .config import RouteConfig, ServerConfig, load_config
from .server import create_app


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config) if args.config else ServerConfig()
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: failed to load config: {exc}", file=sys.stderr)
        return 2

    if args.host is not None:
        cfg.host = args.host
    if args.port is not None:
        if not (0 <= args.port <= 65535):
            print(f"error: invalid port {args.port} (expected 0..65535)", file=sys.stderr)
            return 2
        cfg.port = args.port
    if args.strict_aws:
        cfg.strict_aws = True
    if args.error_casing is not None:
        cfg.error_casing = args.error_casing
    if args.cassette_dir is not None:
        cfg.cassette_dir = Path(args.cassette_dir)
    if args.cassette_mode is not None:
        cfg.cassette_mode = args.cassette_mode
    if args.guardrail_block_term:
        cfg.guardrail_policy.blocked_terms.extend(args.guardrail_block_term)
    if args.guardrail_block_pii:
        cfg.guardrail_policy.block_pii = True

    if args.upstream is not None:
        cfg.routes = [
            RouteConfig(
                model_pattern="*",
                mode="bridge",
                upstream_url=args.upstream,
                upstream_model=args.model,
                upstream_api_key=args.api_key,
            )
        ]
    elif args.mock_reply is not None:
        cfg.routes = [RouteConfig(model_pattern="*", mode="mock", mock_reply=args.mock_reply)]

    try:
        for spec in args.inject_error or []:
            cfg.chaos_rules.append(parse_inject_spec(spec, default_casing=cfg.error_casing))
    except ValueError as exc:
        print(f"error: invalid --inject-error spec: {exc}", file=sys.stderr)
        return 2

    try:
        app = create_app(cfg)
    except (OSError, ValueError) as exc:
        print(f"error: failed to initialize server: {exc}", file=sys.stderr)
        return 2

    if cfg.port == 0:
        print(f"converse-local listening on http://{cfg.host}:0 (ephemeral OS-assigned port)")
    else:
        print(f"converse-local listening on http://{cfg.host}:{cfg.port}")
        print(f"Set AWS_ENDPOINT_URL_BEDROCK_RUNTIME=http://{cfg.host}:{cfg.port}")
    uvicorn.run(app, host=cfg.host, port=cfg.port, ws="none", log_level=args.log_level)
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"Python: {platform.python_version()}")
    for pkg in ("starlette", "uvicorn", "httpx", "boto3", "botocore", "pytest"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  {pkg}: {ver}")
        except ImportError:
            print(f"  {pkg}: not installed")

    try:
        with httpx.Client(trust_env=False, timeout=1.0) as client:
            resp = client.get("http://127.0.0.1:11434/api/tags")
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            print(f"Ollama (127.0.0.1:11434): reachable ({len(models)} models)")
        else:
            print(f"Ollama (127.0.0.1:11434): HTTP {resp.status_code}")
    except httpx.HTTPError:
        print("Ollama (127.0.0.1:11434): not reachable (mock/replay modes still work)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="converse-local",
        description="Local AWS Bedrock Converse / ConverseStream emulator and fault-injection proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the local Bedrock Converse HTTP server.")
    serve.add_argument("--config", type=str, help="Path to converse-local.toml")
    serve.add_argument("--host", type=str, default=None, help="Bind host (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8788)")
    serve.add_argument(
        "--upstream",
        type=str,
        default=None,
        help="OpenAI-compatible upstream URL (e.g. http://127.0.0.1:11434/v1 for Ollama)",
    )
    serve.add_argument("--model", type=str, default=None, help="Override upstream model name")
    serve.add_argument("--api-key", type=str, default=None, help="Optional upstream Bearer token")
    serve.add_argument("--mock-reply", type=str, default=None, help="Static mock reply text")
    serve.add_argument(
        "--strict-aws",
        action="store_true",
        help="Enforce strict Bedrock rules (Nova cachePoint ban, min token thresholds, toolUse pairing)",
    )
    serve.add_argument(
        "--error-casing",
        choices=("camel", "pascal"),
        default=None,
        help="Mid-stream exception casing (default: camel, matching real AWS Bedrock)",
    )
    serve.add_argument(
        "--inject-error",
        action="append",
        help="Inject fault, e.g. 'throttlingException:after=3:hits=1' or 'http429'",
    )
    serve.add_argument(
        "--guardrail-block-term",
        action="append",
        help="Block term in local Guardrail evaluation (repeatable)",
    )
    serve.add_argument(
        "--guardrail-block-pii",
        action="store_true",
        help="Block common PII patterns (SSN, AWS access keys) in local Guardrail evaluation",
    )
    serve.add_argument("--cassette-dir", type=str, default=None, help="Directory for JSONL cassettes")
    serve.add_argument(
        "--cassette-mode",
        choices=("off", "record", "replay", "auto"),
        default=None,
        help="Cassette mode (default: off)",
    )
    serve.add_argument("--log-level", type=str, default="info", help="Uvicorn log level")
    serve.set_defaults(func=_cmd_serve)

    doctor = sub.add_parser("doctor", help="Check local environment and Ollama reachability.")
    doctor.set_defaults(func=_cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
