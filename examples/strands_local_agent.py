"""Run an AWS Strands agent locally against Ollama via converse-local (zero AWS billing).

Prerequisites:
    pip install converse-local strands-agents
    converse-local serve --upstream http://127.0.0.1:11434/v1 --model qwen3:8b --strict-aws
"""

import os

os.environ.setdefault("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://127.0.0.1:8788")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")


def main() -> None:
    try:
        from strands import Agent, tool
        from strands.models import BedrockModel
    except ImportError:
        print("Install strands-agents first: pip install strands-agents")
        return

    @tool
    def lookup_status(service: str) -> str:
        """Return operational status for an internal service."""
        return f"{service}: healthy (p99=14ms)"

    model = BedrockModel(model_id="us.anthropic.claude-sonnet-4-20250514-v1:0")
    agent = Agent(model=model, tools=[lookup_status])
    print(agent("Check the status of billing-api."))


if __name__ == "__main__":
    main()
