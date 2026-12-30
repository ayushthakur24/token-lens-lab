"""Minimal no-framework HTTP client for Ollama's /api/generate endpoint."""

from __future__ import annotations  # Allows modern forward-ref type annotations.

from typing import Any  # Used for untyped JSON payloads returned by httpx.

import httpx  # Lightweight sync HTTP client with built-in MockTransport for tests.
from pydantic import BaseModel, Field  # Typed parsing and validation for API responses.

from token_lens.config import Settings, get_settings  # Reuse centralized configuration.


# Each token generation step can include a list of alternative candidate tokens
# alongside the natural-log probability the model assigned before sampling. Modeling
# this explicitly lets every lab inspect the raw distribution instead of indexing raw dicts.
class TopLogprobCandidate(BaseModel):
    """A single candidate token and its log-probability at one step."""

    token: str  # Decoded text fragment for this candidate token.
    logprob: float  # Natural log probability ln(p); always <= 0.
    bytes: list[int] | None = None  # Optional raw UTF-8 byte sequence from Ollama.


# Represents the single token that was actually emitted at position t in the output,
# plus the optional top-k runner-up candidates that we use to measure entropy.
class TokenLogprob(BaseModel):
    """The chosen token and optional top-k alternative candidates."""

    token: str  # Exact token selected by the sampler at this step.
    logprob: float  # Model's ln(p) for the selected token.
    bytes: list[int] | None = None  # Optional raw UTF-8 bytes for debugging whitespace/emojis.
    top_logprobs: list[TopLogprobCandidate] = Field(default_factory=list)  # Runner-up candidates.


# Sampling hyperparameters control how logits are reshaped into a probability
# distribution before drawing the next token. Keeping them in a Pydantic model
# validates ranges up front (for example, top_p must lie in (0, 1]) and omits unset
# fields so Ollama applies its own defaults instead of receiving nulls.
class GenerationOptions(BaseModel):
    """Sampling controls forwarded to Ollama's `options` object."""

    temperature: float | None = Field(default=None, ge=0.0)  # 0.0 = greedy argmax; >1 flattens logits.
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)  # Nucleus cutoff by cumulative mass.
    top_k: int | None = Field(default=None, ge=1)  # Restrict sampling to the k highest-scoring tokens.
    num_predict: int | None = Field(default=None, ge=1)  # Hard cap on generated tokens per call.
    seed: int | None = None  # Fixed RNG seed for reproducible side-by-side comparisons.

    def to_ollama_dict(self) -> dict[str, Any]:
        # Strip None values so Ollama uses model defaults for unspecified knobs.
        return {k: v for k, v in self.model_dump().items() if v is not None}


# Unified response wrapper returned by OllamaClient.generate(). Besides the text,
# we retain timing and token-count fields (including cached prompt tokens) because
# later labs (Step 2 latency, Step 3 prefix/KV caching) benchmark those directly.
class GenerationResult(BaseModel):
    """Parsed response from Ollama /api/generate."""

    model: str  # Actual model tag reported by the server.
    response: str  # Generated text body.
    done_reason: str | None = None  # Why generation stopped (e.g. "stop" vs "length").
    prompt_eval_count: int | None = None  # Number of prompt tokens processed.
    prompt_eval_cached_count: int | None = None  # Prompt tokens served from KV prefix cache.
    eval_count: int | None = None  # Number of newly generated tokens.
    total_duration_ns: int | None = None  # Wall-clock latency reported by Ollama in nanoseconds.
    logprobs: list[TokenLogprob] = Field(default_factory=list)  # Per-token logprob trace.


# Using a thin wrapper around httpx instead of an SDK or agent framework keeps every
# byte sent over the wire transparent. That makes it easy to inspect exact request
# payloads (like `logprobs` in Step 1 or grammar-constrained `format` in Step 2) and
# swap in httpx.MockTransport inside unit tests with zero external dependencies.
class OllamaClient:
    """Thin synchronous client wrapping Ollama REST endpoints."""

    def __init__(
        self,
        settings: Settings | None = None,  # Optional override for tests or custom servers.
        transport: httpx.BaseTransport | None = None,  # Inject MockTransport in unit tests.
    ) -> None:
        self.settings = settings or get_settings()  # Fall back to cached default settings.
        self._client = httpx.Client(
            base_url=self.settings.ollama_base_url.rstrip("/"),  # Normalize trailing slash.
            timeout=self.settings.request_timeout_seconds,  # Cover cold model loads.
            transport=transport,  # None uses normal TCP networking.
        )

    def close(self) -> None:
        # Release underlying HTTP connection pool sockets cleanly.
        self._client.close()

    def __enter__(self) -> OllamaClient:
        # Support `with OllamaClient() as client:` so sockets always close on exit.
        return self

    def __exit__(self, *_: object) -> None:
        # Guarantee cleanup even if an experiment raises an exception mid-run.
        self.close()

    def list_models(self) -> list[str]:
        """Return installed Ollama model names."""
        resp = self._client.get("/api/tags")  # Query Ollama's local model registry.
        resp.raise_for_status()  # Fail loudly on HTTP 4xx/5xx instead of silent empty lists.
        data = resp.json()  # Parse JSON body into a Python dict.
        return [m["name"] for m in data.get("models", [])]  # Extract just the model tags.

    def generate(
        self,
        prompt: str,  # Raw prompt string sent to the model.
        *,
        model: str | None = None,  # Optional per-call model override.
        options: GenerationOptions | None = None,  # Optional sampling knobs.
        logprobs: bool = False,  # When True, Ollama includes chosen-token logprobs.
        top_logprobs: int | None = None,  # When set, include top-k candidate logprobs per step.
        output_format: str | dict[str, Any] | None = None,  # Step 2: "json" or a JSON Schema dict.
    ) -> GenerationResult:
        """Call Ollama /api/generate (non-streaming) and parse logprobs."""
        # Non-streaming mode simplifies benchmarking and logprob capture because Ollama
        # returns the entire response, timing metrics, and logprobs in one JSON object.
        payload: dict[str, Any] = {
            "model": model or self.settings.ollama_model,  # Use explicit tag or configured default.
            "prompt": prompt,  # Text prompt to complete.
            "stream": False,  # Return one complete JSON response rather than NDJSON chunks.
        }
        if options is not None:
            opts = options.to_ollama_dict()  # Drop None fields so Ollama applies defaults.
            if opts:
                payload["options"] = opts  # Attach only if at least one sampling option was set.
        if logprobs:
            payload["logprobs"] = True  # Request per-token log-probabilities.
        if top_logprobs is not None:
            payload["top_logprobs"] = top_logprobs  # Request top-k alternatives for entropy math.
        if output_format is not None:
            # Passing "json" forces syntactically valid JSON; passing a JSON Schema dict
            # enables Ollama's grammar-constrained decoding so invalid tokens are masked out.
            payload["format"] = output_format  # Ollama expects the key name "format".

        resp = self._client.post("/api/generate", json=payload)  # Send POST request as JSON.
        resp.raise_for_status()  # Surface HTTP errors (e.g. 404 missing model, 500 OOM).
        data = resp.json()  # Decode server response JSON.

        raw_logprobs = data.get("logprobs") or []  # Default to empty list if omitted or null.
        parsed_logprobs = [TokenLogprob.model_validate(item) for item in raw_logprobs]  # Validate each step.

        return GenerationResult(
            model=data.get("model", payload["model"]),  # Prefer server-reported model tag.
            response=data.get("response", ""),  # Generated completion string.
            done_reason=data.get("done_reason"),  # Completion stop reason.
            prompt_eval_count=data.get("prompt_eval_count"),  # Prompt token count.
            prompt_eval_cached_count=data.get("prompt_eval_cached_count"),  # KV-cached prompt tokens.
            eval_count=data.get("eval_count"),  # Output token count.
            total_duration_ns=data.get("total_duration"),  # End-to-end server duration (ns).
            logprobs=parsed_logprobs,  # Structured per-token logprob trace.
        )
