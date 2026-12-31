"""Unit tests for Step 5 (hallucination_eval) using mocked Ollama responses."""

from __future__ import annotations

import json

import httpx
import pytest

from token_lens.client import OllamaClient
from token_lens.config import Settings
from token_lens.hallucination_eval import (
    AbstentionCase,
    ClaimCase,
    compute_pass_at_k,
    compute_pass_pow_k,
    run_abstention_eval,
    run_claim_verification,
    run_reliability_eval,
)


def _mock_client(handler) -> OllamaClient:
    settings = Settings(ollama_base_url="http://mock-ollama", ollama_model="llama3.2:3b")
    return OllamaClient(settings=settings, transport=httpx.MockTransport(handler))


def test_pass_at_k_and_pass_pow_k() -> None:
    assert compute_pass_at_k([True, False, True]) is True
    assert compute_pass_pow_k([True, False, True]) is False
    assert compute_pass_pow_k([True, True, True]) is True
    assert compute_pass_at_k([]) is False
    assert compute_pass_pow_k([]) is False


def test_run_claim_verification_scores_accuracy() -> None:
    cases = [
        ClaimCase(context="A is 1.", claim="A is 1.", expected_verdict="supported"),
        ClaimCase(context="A is 1.", claim="B is 2.", expected_verdict="unsupported"),
    ]
    replies = [
        {"verdict": "supported", "evidence_quote": "A is 1.", "reason": "Matches context."},
        {"verdict": "contradicted", "evidence_quote": "", "reason": "Wrong label."},
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.dumps(replies[idx])
        idx += 1
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": body})

    with _mock_client(handler) as client:
        results, acc = run_claim_verification(client, cases=cases)

    assert [r.correct for r in results] == [True, False]
    assert acc == pytest.approx(0.5)


def test_run_abstention_eval_tracks_hallucination_rate() -> None:
    cases = [
        AbstentionCase(
            context="Rate limit is 60 req/min.",
            question="What is the rate limit?",
            answerable=True,
            expected_substring="60",
        ),
        AbstentionCase(
            context="Rate limit is 60 req/min.",
            question="What is the enterprise limit?",
            answerable=False,
        ),
    ]
    replies = [
        {"abstained": False, "answer": "60 requests per minute"},
        {"abstained": False, "answer": "1000 requests per minute"},  # Hallucination!
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.dumps(replies[idx])
        idx += 1
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": body})

    with _mock_client(handler) as client:
        results, ans_acc, abs_rate, hall_rate = run_abstention_eval(client, cases=cases)

    assert results[0].passed is True
    assert results[1].passed is False
    assert ans_acc == pytest.approx(1.0)
    assert abs_rate == pytest.approx(0.0)
    assert hall_rate == pytest.approx(1.0)


def test_run_reliability_eval_diverges_pass_at_k_and_pass_pow_k() -> None:
    replies = [
        {"abstained": True, "answer": ""},
        {"abstained": False, "answer": "5000"},
        {"abstained": True, "answer": ""},
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        body = json.dumps(replies[idx])
        idx += 1
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": body})

    with _mock_client(handler) as client:
        rel = run_reliability_eval(client, k=3, temperature=0.7)

    assert rel.trial_passes == [True, False, True]
    assert rel.pass_at_k is True
    assert rel.pass_pow_k is False
    assert rel.single_run_rate == pytest.approx(2 / 3, abs=1e-4)
