"""Unit tests for Step 3 (context_lab) with mocked Ollama HTTP responses."""

from __future__ import annotations  # Enable modern union type syntax.

import json  # Decode request bodies inside MockTransport handlers.

import httpx  # Built-in MockTransport avoids live Ollama calls in CI.
import pytest  # Used for pytest.raises validation checks.

from token_lens.client import OllamaClient  # Our thin HTTP wrapper.
from token_lens.config import Settings  # Direct settings override for isolated tests.
from token_lens.context_lab import (  # Functions under test.
    DEFAULT_EXPECTED,
    build_haystack_prompt,
    run_lost_in_the_middle,
    run_prefix_cache_benchmark,
    warmup_model,
)


def _mock_client(handler) -> OllamaClient:
    # Build an OllamaClient backed by an in-memory mock transport handler.
    settings = Settings(ollama_base_url="http://mock-ollama", ollama_model="llama3.2:3b")
    return OllamaClient(settings=settings, transport=httpx.MockTransport(handler))


def test_build_haystack_prompt_places_needle_correctly() -> None:
    # Verify start (0.0) places the needle before Memo 1 and end (1.0) places it after the last memo.
    start_prompt = build_haystack_prompt(num_docs=4, position=0.0)
    end_prompt = build_haystack_prompt(num_docs=4, position=1.0)
    assert start_prompt.index("Memo NOTE:") < start_prompt.index("Memo 1:")
    assert end_prompt.index("Memo NOTE:") > end_prompt.index("Memo 4:")

    with pytest.raises(ValueError):
        build_haystack_prompt(num_docs=4, position=1.5)  # Out-of-range position must fail loudly.


def test_warmup_model_sends_single_token_request() -> None:
    # Confirm warmup requests num_predict=1 so cold-start overhead is minimal.
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": "ok"})

    with _mock_client(handler) as client:
        warmup_model(client)

    assert captured["options"]["num_predict"] == 1


def test_run_lost_in_the_middle_scores_hits_and_misses() -> None:
    # Simulate a U-shaped recall curve: start and end hit, middle misses.
    call_idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        answer = DEFAULT_EXPECTED if call_idx != 2 else "UNKNOWN"  # Miss on middle position.
        return httpx.Response(
            200,
            json={"model": "llama3.2:3b", "response": answer, "prompt_eval_count": 120},
        )

    with _mock_client(handler) as client:
        results = run_lost_in_the_middle(client, num_docs=4, positions=[0.0, 0.5, 1.0])

    assert [r.hit for r in results] == [True, False, True]
    assert all(r.prompt_tokens == 120 for r in results)


def test_run_prefix_cache_benchmark_computes_hit_ratios() -> None:
    # Simulate cold (0 cached), warm (450/500 cached), and invalidated (0 cached) runs.
    responses = [
        {"prompt_eval_count": 500, "prompt_eval_cached_count": 0},
        {"prompt_eval_count": 500, "prompt_eval_cached_count": 450},
        {"prompt_eval_count": 508, "prompt_eval_cached_count": 0},
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        meta = responses[idx]
        idx += 1
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": "summary", **meta})

    with _mock_client(handler) as client:
        trials, speedup = run_prefix_cache_benchmark(client, prefix_repeats=4)

    assert [t.label for t in trials] == ["cold_prefix", "warm_prefix", "invalidated_prefix"]
    assert trials[0].cache_hit_ratio == 0.0
    assert trials[1].cache_hit_ratio == pytest.approx(0.9)
    assert trials[2].cache_hit_ratio == 0.0
    assert speedup is not None and speedup > 0.0
