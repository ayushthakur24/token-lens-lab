"""Unit tests for Step 2 (structured_outputs) using mocked Ollama HTTP responses."""

from __future__ import annotations  # Enable modern type annotations.

import json  # Used to decode request payloads and construct mock JSON responses.

import httpx  # Provides MockTransport so CI tests never need a live Ollama server.

from token_lens.client import OllamaClient  # Our thin HTTP wrapper under test.
from token_lens.config import Settings  # Direct settings override for isolated tests.
from token_lens.structured_outputs import (  # Functions and models being tested.
    IncidentReport,
    extract_raw_json,
    extract_with_native_schema,
    extract_with_pydantic_retry,
    parse_and_validate,
    run_benchmark,
    strip_code_fences,
)

# Reusable valid JSON object that satisfies every constraint on IncidentReport.
VALID_PAYLOAD = {
    "service": "checkout-api",
    "severity": "critical",
    "duration_minutes": 42,
    "root_cause": "Bad TLS certificate rotation",
    "affected_regions": ["us-east-1", "eu-west-1"],
    "customer_impact": True,
}


def _mock_client(handler) -> OllamaClient:
    # Build an OllamaClient routed to an in-memory httpx.MockTransport handler.
    settings = Settings(ollama_base_url="http://mock-ollama", ollama_model="llama3.2:3b")
    return OllamaClient(settings=settings, transport=httpx.MockTransport(handler))


def test_strip_code_fences() -> None:
    # Ensure markdown-wrapped JSON fences are stripped while plain JSON passes through.
    fenced = 'Here is the result:\n```json\n{"a": 1}\n```'
    assert strip_code_fences(fenced) == '{"a": 1}'
    assert strip_code_fences('  {"a": 1}  ') == '{"a": 1}'


def test_parse_and_validate_catches_syntax_and_schema_errors() -> None:
    # Verify both valid parsing and explicit error reporting for bad JSON / bad literal.
    parsed, err = parse_and_validate(json.dumps(VALID_PAYLOAD), IncidentReport)
    assert parsed is not None and err is None
    assert parsed.duration_minutes == 42

    bad_json, err_json = parse_and_validate("{not json", IncidentReport)
    assert bad_json is None and err_json is not None and "JSONDecodeError" in err_json

    bad_schema_payload = {**VALID_PAYLOAD, "severity": "catastrophic"}  # Invalid Literal value.
    bad_schema, err_schema = parse_and_validate(json.dumps(bad_schema_payload), IncidentReport)
    assert bad_schema is None and err_schema is not None and "ValidationError" in err_schema


def test_extract_raw_json_fails_on_invalid_output() -> None:
    # Raw single-shot extraction should report valid=False with exactly 1 attempt.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": "Sure! Here you go: nope"})

    with _mock_client(handler) as client:
        outcome = extract_raw_json(client, "Checkout API failed", IncidentReport)

    assert outcome.valid is False
    assert outcome.attempts == 1
    assert outcome.error is not None and "JSONDecodeError" in outcome.error


def test_extract_with_pydantic_retry_recovers_using_error_feedback() -> None:
    # Simulate attempt 1 returning an invalid severity literal, verify attempt 2 receives
    # the ValidationError inside its prompt, and confirm attempt 2 succeeds.
    prompts_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompts_seen.append(body["prompt"])
        if len(prompts_seen) == 1:
            bad = {**VALID_PAYLOAD, "severity": "urgent"}  # Triggers Literal ValidationError.
            return httpx.Response(200, json={"model": "llama3.2:3b", "response": json.dumps(bad)})
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": json.dumps(VALID_PAYLOAD)})

    with _mock_client(handler) as client:
        outcome = extract_with_pydantic_retry(client, "Checkout API failed", IncidentReport, max_retries=3)

    assert outcome.valid is True
    assert outcome.attempts == 2
    assert "ValidationError" in prompts_seen[1]  # Feedback loop actually injected the error.


def test_extract_with_native_schema_sends_format_payload() -> None:
    # Verify OllamaClient forwards Pydantic's JSON Schema under the `format` key.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": json.dumps(VALID_PAYLOAD)})

    with _mock_client(handler) as client:
        outcome = extract_with_native_schema(client, "Checkout API failed", IncidentReport)

    assert outcome.valid is True
    assert outcome.attempts == 1
    assert captured["format"] == IncidentReport.model_json_schema()


def test_run_benchmark_summarizes_all_three_strategies() -> None:
    # Run the full benchmark over 1 case and verify summary rows cover all 3 strategies.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": json.dumps(VALID_PAYLOAD)})

    with _mock_client(handler) as client:
        report = run_benchmark(client, cases=["Checkout API failed"], max_retries=2)

    assert [s.strategy for s in report.summaries] == ["raw_json", "pydantic_retry", "native_schema"]
    assert all(s.pass_rate == 1.0 for s in report.summaries)
    assert len(report.outcomes) == 3
