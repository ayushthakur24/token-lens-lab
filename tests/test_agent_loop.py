"""Unit tests for Step 4 (raw ReAct agent_loop) using mocked Ollama responses."""

from __future__ import annotations  # Enable modern union type syntax.

import json  # Decode request bodies and serialize scripted AgentAction replies.

import httpx  # Built-in MockTransport avoids live Ollama calls in CI.
import pytest  # Used for pytest.raises and approximate float assertions.

from token_lens.agent_loop import (  # Functions and models under test.
    AgentAction,
    build_default_tools,
    execute_tool,
    run_agent,
    tool_calculator,
    tool_lookup_service_slo,
    tool_minutes_allowed_downtime,
)
from token_lens.client import OllamaClient  # Our thin HTTP wrapper.
from token_lens.config import Settings  # Direct settings override for isolated tests.


def _mock_client(handler) -> OllamaClient:
    # Build an OllamaClient routed to an in-memory mock transport handler.
    settings = Settings(ollama_base_url="http://mock-ollama", ollama_model="llama3.2:3b")
    return OllamaClient(settings=settings, transport=httpx.MockTransport(handler))


def test_tool_calculator_safe_eval() -> None:
    # Verify basic arithmetic works while arbitrary function calls are rejected.
    assert tool_calculator("30 * 24 * 60 * 0.0005") == "21.6"
    with pytest.raises(ValueError):
        tool_calculator("__import__('os').system('echo hi')")


def test_slo_and_downtime_tools() -> None:
    # Confirm lookup returns expected JSON and downtime math matches 99.95% over 30 days.
    slo = json.loads(tool_lookup_service_slo("checkout-api"))
    assert slo["slo_percent"] == 99.95
    assert tool_minutes_allowed_downtime(99.95, 30) == "21.6"
    # Small models often pass numeric tool args as strings; boundary coercion handles it.
    assert tool_minutes_allowed_downtime("99.95", "30") == "21.6"

    with pytest.raises(ValueError):
        tool_lookup_service_slo("does-not-exist")


def test_execute_tool_returns_error_string_instead_of_crashing() -> None:
    # Unknown tools or bad args must return an ERROR observation so the agent can recover.
    tools = build_default_tools()
    assert execute_tool(tools, "nope", {}).startswith("ERROR: Unknown tool")
    assert execute_tool(tools, "minutes_allowed_downtime", {"slo_percent": 150}).startswith("ERROR calling")


def test_run_agent_multi_step_tool_call_to_final_answer() -> None:
    # Script a 3-step run: lookup SLO -> compute downtime -> final_answer.
    scripted = [
        AgentAction(
            thought="Look up checkout-api SLO first.",
            action="tool_call",
            tool_name="lookup_service_slo",
            tool_args={"service": "checkout-api"},
        ),
        AgentAction(
            thought="Compute 30-day allowed downtime for 99.95%.",
            action="tool_call",
            tool_name="minutes_allowed_downtime",
            tool_args={"slo_percent": 99.95, "window_days": 30},
        ),
        AgentAction(
            thought="Return the verified answer.",
            action="final_answer",
            final_answer="checkout-api allows 21.6 minutes of downtime per 30 days.",
        ),
    ]
    idx = 0
    seen_formats: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.loads(request.content)
        seen_formats.append(body.get("format", {}))
        reply = scripted[idx].model_dump_json()
        idx += 1
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": reply})

    with _mock_client(handler) as client:
        report = run_agent(client, "Compute checkout-api monthly allowed downtime", max_steps=5)

    assert report.completed is True
    assert report.steps_taken == 3
    assert report.final_answer is not None and "21.6" in report.final_answer
    assert seen_formats[0] == AgentAction.model_json_schema()  # Native schema passed to Ollama.


def test_run_agent_respects_max_steps_guardrail() -> None:
    # Ensure a looping model terminates cleanly when max_steps is reached.
    loop_action = AgentAction(
        thought="Keep checking.",
        action="tool_call",
        tool_name="lookup_service_slo",
        tool_args={"service": "checkout-api"},
    ).model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": loop_action})

    with _mock_client(handler) as client:
        report = run_agent(client, "Loop forever", max_steps=2)

    assert report.completed is False
    assert report.steps_taken == 2
    assert report.final_answer is None
