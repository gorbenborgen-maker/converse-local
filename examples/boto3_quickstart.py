"""Minimal boto3 example talking to converse-local via AWS_ENDPOINT_URL_BEDROCK_RUNTIME."""

import os

import boto3


def main() -> None:
    os.environ.setdefault("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://127.0.0.1:8787")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", "test")
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test")
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

    client = boto3.client("bedrock-runtime")
    resp = client.converse(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": "Say hello in one sentence."}]}],
    )
    print(resp["output"]["message"]["content"][0]["text"])


if __name__ == "__main__":
    main()
