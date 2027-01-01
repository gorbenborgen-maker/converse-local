"""Pytest example verifying retry handling for mid-stream camelCase throttlingException."""

import boto3
import pytest
from botocore.exceptions import EventStreamError


def test_midstream_throttling_retry(converse_local) -> None:
    converse_local.set_mock_response("Recovered stream output after retry.")
    converse_local.inject_error("throttlingException", after_chunks=2, casing="camel", hits=1)

    client = boto3.client("bedrock-runtime")

    # First call fails mid-stream with camelCase throttlingException
    first = client.converse_stream(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": "ping"}]}],
    )
    with pytest.raises(EventStreamError):
        for _ev in first["stream"]:
            pass

    # Second call succeeds cleanly
    second = client.converse_stream(
        modelId="us.anthropic.claude-sonnet-4-20250514-v1:0",
        messages=[{"role": "user", "content": [{"text": "ping"}]}],
    )
    text = "".join(
        ev["contentBlockDelta"]["delta"]["text"]
        for ev in second["stream"]
        if "contentBlockDelta" in ev
    )
    assert text == "Recovered stream output after retry."
