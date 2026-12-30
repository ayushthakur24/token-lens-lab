"""Unit tests for Step 1 (sampling_lab + OllamaClient) with mocked HTTP."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from token_lens.client import GenerationOptions, OllamaClient
from token_lens.config import Settings
from token_lens.sampling_lab import (
    SweepPreset,
    format_ascii_distribution,
    inspect_next_token_distribution,
    logprob_to_prob,
    perplexity_from_logprobs,
    run_sampling_sweep,
    shannon_entropy_nats,
)


def _mock_client(handler) -> OllamaClient:
    settings = Settings(ollama_base_url="http://mock-ollama", ollama_model="llama3.2:3b")
    return OllamaClient(settings=settings, transport=httpx.MockTransport(handler))


def test_logprob_to_prob() -> None:
    assert logprob_to_prob(0.0) == pytest.approx(1.0)
    assert logprob_to_prob(math.log(0.25)) == pytest.approx(0.25)


def test_shannon_entropy_uniform_and_certain() -> None:
    # Two equally likely tokens -> ln(2) nats
    uniform = [math.log(0.5), math.log(0.5)]
    assert shannon_entropy_nats(uniform) == pytest.approx(math.log(2), rel=1e-5)

    # Single certain token -> 0 nats
    assert shannon_entropy_nats([0.0]) == pytest.approx(0.0)
    assert shannon_entropy_nats([]) == 0.0


def test_perplexity_from_logprobs() -> None:
    assert perplexity_from_logprobs([0.0, 0.0]) == pytest.approx(1.0)
    assert perplexity_from_logprobs([math.log(0.5), math.log(0.5)]) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        perplexity_from_logprobs([])


def test_client_sends_logprobs_and_parses_response() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "response": " Paris",
                "done_reason": "length",
                "prompt_eval_count": 6,
                "eval_count": 1,
                "logprobs": [
                    {
                        "token": " Paris",
                        "logprob": -0.05,
                        "top_logprobs": [
                            {"token": " Paris", "logprob": -0.05},
                            {"token": " Lyon", "logprob": -3.2},
                        ],
                    }
                ],
            },
        )

    with _mock_client(handler) as client:
        res = client.generate(
            "The capital of France is",
            options=GenerationOptions(temperature=0.0, num_predict=1, seed=42),
            logprobs=True,
            top_logprobs=2,
        )

    assert captured["path"] == "/api/generate"
    assert captured["body"]["logprobs"] is True
    assert captured["body"]["top_logprobs"] == 2
    assert captured["body"]["options"] == {"temperature": 0.0, "num_predict": 1, "seed": 42}
    assert res.response == " Paris"
    assert len(res.logprobs) == 1
    assert res.logprobs[0].top_logprobs[0].token == " Paris"


def test_inspect_next_token_distribution_and_format() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "response": " Paris",
                "logprobs": [
                    {
                        "token": " Paris",
                        "logprob": math.log(0.9),
                        "top_logprobs": [
                            {"token": " Paris", "logprob": math.log(0.9)},
                            {"token": " Lyon", "logprob": math.log(0.08)},
                        ],
                    }
                ],
            },
        )

    with _mock_client(handler) as client:
        snap = inspect_next_token_distribution(client, "The capital of France is", top_logprobs=2)

    assert snap.chosen_token == " Paris"
    assert snap.chosen_prob == pytest.approx(0.9, abs=1e-4)
    assert snap.top_k_mass == pytest.approx(0.98, abs=1e-4)
    assert snap.entropy_nats > 0.0
    rendered = format_ascii_distribution(snap)
    assert "' Paris'" in rendered
    assert "90.0%" in rendered


def test_run_sampling_sweep() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        temp = body["options"]["temperature"]
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "response": f"Output at temp={temp}",
                "eval_count": 2,
                "logprobs": [
                    {
                        "token": "Output",
                        "logprob": -0.2,
                        "top_logprobs": [
                            {"token": "Output", "logprob": -0.2},
                            {"token": "Result", "logprob": -1.8},
                        ],
                    },
                    {
                        "token": "!",
                        "logprob": -0.1,
                        "top_logprobs": [
                            {"token": "!", "logprob": -0.1},
                            {"token": ".", "logprob": -2.4},
                        ],
                    },
                ],
            },
        )

    presets = [
        SweepPreset(name="greedy", options=GenerationOptions(temperature=0.0, num_predict=4)),
        SweepPreset(name="warm", options=GenerationOptions(temperature=0.8, num_predict=4)),
    ]
    with _mock_client(handler) as client:
        entries = run_sampling_sweep(client, "Hello", presets=presets, top_logprobs=2)

    assert [e.preset for e in entries] == ["greedy", "warm"]
    assert entries[0].token_count == 2
    assert entries[0].perplexity is not None and entries[0].perplexity > 1.0
    assert entries[0].mean_entropy_nats is not None and entries[0].mean_entropy_nats > 0.0
