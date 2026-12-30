"""Step 2: Structured outputs — raw JSON vs Pydantic retry vs native JSON Schema."""

from __future__ import annotations  # Enable modern type annotations (e.g. X | None).

import argparse  # Standard-library CLI parser so users can run this lab directly.
import json  # Used to parse raw model text into Python dicts/lists.
import re  # Regex helper to strip optional ```json ... ``` markdown code fences.
import time  # High-resolution monotonic clock for end-to-end latency measurements.
from collections.abc import Sequence  # Accept any ordered sequence of test cases.
from pathlib import Path  # Cross-platform filesystem paths.
from typing import Literal, TypeVar  # Literal enforces enum-like string fields; TypeVar keeps types generic.

from pydantic import BaseModel, Field, ValidationError  # Pydantic v2 schema + validation error details.

from token_lens.client import GenerationOptions, OllamaClient  # Our raw httpx Ollama wrapper.

# Generic type variable bound to BaseModel so our extraction functions work with any
# Pydantic schema (not only the default IncidentReport schema below).
T = TypeVar("T", bound=BaseModel)


# A realistic extraction schema with multiple constraint types: a literal enum
# ("low" | "medium" | "high" | "critical"), a bounded integer, a list of strings,
# and an optional nullable field. Rich constraints make the difference between
# prompt-only JSON, retry repair, and grammar-constrained native decoding obvious.
class IncidentReport(BaseModel):
    """Target Pydantic v2 schema extracted from messy incident notes."""

    service: str = Field(..., min_length=1, description="Affected service or component name.")  # Required non-empty string.
    severity: Literal["low", "medium", "high", "critical"] = Field(
        ...,  # Required field.
        description="Incident severity level.",  # Guides schema generation.
    )
    duration_minutes: int = Field(
        ...,  # Required field.
        ge=0,  # Must be non-negative; catches "-5" or string values during validation.
        description="Total outage or degradation duration in minutes.",
    )
    root_cause: str = Field(..., min_length=1, description="Concise summary of the root cause.")  # Required string.
    affected_regions: list[str] = Field(
        default_factory=list,  # Empty list if no regions are mentioned in the text.
        description="List of affected cloud regions or zones.",
    )
    customer_impact: bool = Field(
        ...,  # Required boolean; small models often emit "yes"/"no" instead of true/false.
        description="True if external users were impacted, otherwise false.",
    )


# Small built-in eval set of messy, realistic ops snippets. Keeping these inline
# avoids external downloads so anyone can run Step 2 right after cloning the repo.
DEFAULT_CASES: list[str] = [
    (
        "Checkout API went down in us-east-1 and eu-west-1 for 42 minutes after a bad "
        "TLS certificate rotation. Users could not place orders. Treating as critical."
    ),
    (
        "Minor alert on billing-worker: queue lag spiked for about 15 mins because "
        "Redis hit maxmemory. No customer-facing errors. Severity low."
    ),
    (
        "Auth gateway returned 502s across ap-south-1 for roughly an hour and a half "
        "(90 min) due to an exhausted Postgres connection pool. Logins failed globally. High severity."
    ),
]

# Precompiled regex that extracts content inside ```json ... ``` or ``` ... ``` fences
# because instruction-tuned LLMs frequently wrap JSON in markdown even when asked not to.
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


# Cleans up common markdown framing around JSON output without trying to silently
# fix broken syntax or missing fields. That keeps Strategy A honest about how raw
# prompting behaves while still separating formatting noise from schema violations.
def strip_code_fences(text: str) -> str:
    """Return text inside the first markdown code fence if present, else stripped text."""
    match = _FENCE_RE.search(text)  # Look for ```json ... ``` anywhere in the reply.
    if match:
        return match.group(1).strip()  # Return only the fenced payload.
    return text.strip()  # Otherwise trim leading/trailing whitespace.


# Records the outcome of running a single strategy on a single test input. Tracking
# attempts, validity, latency, and error text lets us compare reliability vs cost.
class StrategyOutcome(BaseModel):
    """Result of running one structured-output strategy on one input case."""

    strategy: Literal["raw_json", "pydantic_retry", "native_schema"]  # Which strategy produced this result.
    case_index: int  # Index into the eval case list.
    valid: bool  # True if output parsed AND passed Pydantic validation.
    attempts: int  # Total LLM calls made (1 for raw/native; 1..max_retries for retry).
    latency_ms: float  # Wall-clock time across all attempts in milliseconds.
    error: str | None = None  # Last parse/validation error message if valid is False.
    parsed: dict[str, object] | None = None  # Validated model serialized as a dict on success.
    raw_output: str = ""  # Last raw string returned by the model for inspection.


# Aggregates metrics across all cases for a single strategy so the portfolio report
# shows a clean side-by-side table: pass rate, average retries, and average latency.
class StrategySummary(BaseModel):
    """Aggregate benchmark metrics for one strategy across all cases."""

    strategy: Literal["raw_json", "pydantic_retry", "native_schema"]  # Strategy identifier.
    passed: int  # Number of cases that produced a valid Pydantic object.
    total: int  # Total number of cases evaluated.
    pass_rate: float  # Fraction passed in [0.0, 1.0].
    mean_attempts: float  # Average number of LLM calls per case.
    mean_latency_ms: float  # Average total latency per case in milliseconds.


# Top-level JSON report saved to results/structured_step2.json when --save is passed.
class StructuredReport(BaseModel):
    """Full Step 2 benchmark report."""

    model: str  # Ollama model tag benchmarked.
    summaries: list[StrategySummary]  # Aggregate comparison table.
    outcomes: list[StrategyOutcome]  # Per-case raw results for debugging failures.


# Shared baseline prompt for Strategies A and B. We embed the JSON Schema directly
# inside the prompt text so the model knows the exact field names, types, and enums,
# even though nothing prevents it from ignoring instructions during decoding.
def build_prompt(text: str, schema: type[BaseModel]) -> str:
    """Build a prompt requesting a JSON object matching ``schema``."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)  # Serialize Pydantic schema to JSON Schema.
    return (
        "Extract the incident details from the text below.\n"
        "Return ONLY a single valid JSON object matching this JSON Schema. "
        "Do not include markdown fences or extra commentary.\n\n"
        f"JSON Schema:\n{schema_json}\n\n"
        f"Incident text:\n{text}"
    )


# Helper shared by every strategy: parses text as JSON and validates it against the
# Pydantic model. Returns either (validated_instance, None) or (None, error_message)
# so callers can feed exact error messages back to the model in Strategy B.
def parse_and_validate(raw_text: str, schema: type[T]) -> tuple[T | None, str | None]:
    """Parse JSON and validate against a Pydantic v2 model."""
    cleaned = strip_code_fences(raw_text)  # Strip ```json fences if the model added them.
    try:
        data = json.loads(cleaned)  # Step 1: ensure syntactically valid JSON.
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc}"  # Return exact syntax error and position.

    try:
        parsed = schema.model_validate(data)  # Step 2: enforce field types, literals, and bounds.
    except ValidationError as exc:
        return None, f"ValidationError: {exc}"  # Return structured field-by-field errors.

    return parsed, None  # Both syntax and schema validation succeeded.


# Strategy A (Baseline): single prompt, no retries, no grammar constraints. This shows
# what happens in naive production code that simply asks an LLM "return JSON only" and
# trusts the output. Low latency on the happy path, but fragile on smaller models.
def extract_raw_json(
    client: OllamaClient,  # Active Ollama HTTP client.
    text: str,  # Unstructured incident note to extract from.
    schema: type[T],  # Target Pydantic model class.
    *,
    case_index: int = 0,  # Label for benchmark reporting.
    model: str | None = None,  # Optional model override.
) -> StrategyOutcome:
    """Single-shot prompt-only JSON extraction (no retry, no native schema)."""
    prompt = build_prompt(text, schema)  # Embed JSON Schema in prompt instructions.
    start = time.perf_counter()  # Start high-resolution wall-clock timer.
    res = client.generate(
        prompt,
        model=model,
        options=GenerationOptions(temperature=0.0, num_predict=256, seed=42),  # Greedy for deterministic extraction.
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0  # Convert elapsed seconds to ms.
    parsed, err = parse_and_validate(res.response, schema)  # Validate response strictly.

    return StrategyOutcome(
        strategy="raw_json",
        case_index=case_index,
        valid=parsed is not None,
        attempts=1,  # Always exactly one LLM call.
        latency_ms=round(elapsed_ms, 2),
        error=err,
        parsed=parsed.model_dump() if parsed is not None else None,
        raw_output=res.response.strip(),
    )


# Strategy B (Pydantic Retry / Self-Repair): runs up to `max_retries` attempts. When
# parsing or validation fails, we append the model's invalid output and the exact
# Pydantic ValidationError back into the prompt. This turns Pydantic into an automated
# verifier loop—recovering from most mistakes at the cost of extra tokens and latency.
def extract_with_pydantic_retry(
    client: OllamaClient,  # Active Ollama HTTP client.
    text: str,  # Unstructured incident note.
    schema: type[T],  # Target Pydantic model class.
    *,
    case_index: int = 0,  # Label for benchmark reporting.
    model: str | None = None,  # Optional model override.
    max_retries: int = 3,  # Maximum total attempts before giving up.
) -> StrategyOutcome:
    """Prompt-based JSON extraction with Pydantic error feedback retry loop."""
    base_prompt = build_prompt(text, schema)  # Initial extraction prompt.
    prompt = base_prompt  # Current prompt (updated with error feedback on retry).
    start = time.perf_counter()  # Measure total latency across all retry attempts.
    last_raw = ""  # Track most recent model reply for debugging.
    last_err: str | None = None  # Track most recent error string.

    for attempt in range(1, max_retries + 1):
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=0.0, num_predict=256, seed=42),  # Greedy decoding.
        )
        last_raw = res.response.strip()  # Save latest output.
        parsed, err = parse_and_validate(res.response, schema)  # Check syntax + schema.
        if parsed is not None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0  # Stop timer on success.
            return StrategyOutcome(
                strategy="pydantic_retry",
                case_index=case_index,
                valid=True,
                attempts=attempt,  # Record how many calls it took to succeed.
                latency_ms=round(elapsed_ms, 2),
                parsed=parsed.model_dump(),
                raw_output=last_raw,
            )

        last_err = err  # Store failure reason.
        # Feed the exact failure back to the model so it fixes only what broke rather
        # than guessing blindly on the next attempt.
        prompt = (
            f"{base_prompt}\n\n"
            f"Your previous response was invalid:\n{last_raw}\n\n"
            f"Validation error:\n{last_err}\n\n"
            "Fix the error and return ONLY the corrected valid JSON object."
        )

    elapsed_ms = (time.perf_counter() - start) * 1000.0  # Stop timer after exhausting retries.
    return StrategyOutcome(
        strategy="pydantic_retry",
        case_index=case_index,
        valid=False,
        attempts=max_retries,  # Used the full retry budget.
        latency_ms=round(elapsed_ms, 2),
        error=last_err,
        raw_output=last_raw,
    )


# Strategy C (Native JSON Schema / Grammar-Constrained Decoding): passes Pydantic's
# generated JSON Schema directly into Ollama's `format` parameter. During decoding,
# Ollama masks out every token that would violate the grammar, guaranteeing valid JSON
# matching the schema on the first attempt without retry loops.
def extract_with_native_schema(
    client: OllamaClient,  # Active Ollama HTTP client.
    text: str,  # Unstructured incident note.
    schema: type[T],  # Target Pydantic model class.
    *,
    case_index: int = 0,  # Label for benchmark reporting.
    model: str | None = None,  # Optional model override.
) -> StrategyOutcome:
    """Extraction using Ollama's native `format=<json_schema>` constrained decoding."""
    prompt = build_prompt(text, schema)  # Keep the prompt identical for an apples-to-apples test.
    json_schema = schema.model_json_schema()  # Convert Pydantic model into standard JSON Schema dict.
    start = time.perf_counter()  # Start wall-clock timer.
    res = client.generate(
        prompt,
        model=model,
        options=GenerationOptions(temperature=0.0, num_predict=256, seed=42),  # Greedy decoding.
        output_format=json_schema,  # Enables Ollama grammar-constrained decoding for this schema.
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0  # Stop timer.
    parsed, err = parse_and_validate(res.response, schema)  # Still validate! Never blindly trust external I/O.

    return StrategyOutcome(
        strategy="native_schema",
        case_index=case_index,
        valid=parsed is not None,
        attempts=1,  # Constrained decoding aims for single-shot validity.
        latency_ms=round(elapsed_ms, 2),
        error=err,
        parsed=parsed.model_dump() if parsed is not None else None,
        raw_output=res.response.strip(),
    )


# Aggregates per-case outcomes into one summary row per strategy so we can compare
# pass rate, retry overhead, and latency cleanly side by side.
def summarize_outcomes(outcomes: Sequence[StrategyOutcome]) -> list[StrategySummary]:
    """Group StrategyOutcome records by strategy and compute summary metrics."""
    summaries: list[StrategySummary] = []  # Final ordered summary list.
    for strategy in ("raw_json", "pydantic_retry", "native_schema"):
        group = [o for o in outcomes if o.strategy == strategy]  # Filter to one strategy.
        if not group:
            continue  # Skip strategies that were not executed.
        total = len(group)  # Number of cases in this group.
        passed = sum(1 for o in group if o.valid)  # Count valid outputs.
        summaries.append(
            StrategySummary(
                strategy=strategy,
                passed=passed,
                total=total,
                pass_rate=round(passed / total, 4),  # Fraction passed in [0, 1].
                mean_attempts=round(sum(o.attempts for o in group) / total, 2),  # Average LLM calls.
                mean_latency_ms=round(sum(o.latency_ms for o in group) / total, 1),  # Average latency.
            )
        )
    return summaries


# Runs all three strategies across the same eval cases and returns a single report.
def run_benchmark(
    client: OllamaClient,  # Active Ollama client.
    cases: Sequence[str] = DEFAULT_CASES,  # Eval inputs to test every strategy on.
    schema: type[T] = IncidentReport,  # Pydantic schema to extract.
    *,
    model: str | None = None,  # Optional model override.
    max_retries: int = 3,  # Retry budget for Strategy B.
) -> StructuredReport:
    """Benchmark raw_json, pydantic_retry, and native_schema on identical inputs."""
    outcomes: list[StrategyOutcome] = []  # Collect every (strategy, case) outcome.
    for idx, text in enumerate(cases):
        outcomes.append(extract_raw_json(client, text, schema, case_index=idx, model=model))
        outcomes.append(
            extract_with_pydantic_retry(
                client, text, schema, case_index=idx, model=model, max_retries=max_retries
            )
        )
        outcomes.append(extract_with_native_schema(client, text, schema, case_index=idx, model=model))

    effective_model = model or client.settings.ollama_model  # Resolve model label for the report.
    return StructuredReport(
        model=effective_model,
        summaries=summarize_outcomes(outcomes),
        outcomes=outcomes,
    )


def save_report(report: StructuredReport, output_path: Path) -> Path:
    """Persist the Step 2 benchmark report as pretty-printed JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Create results/ if missing.
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")  # Write UTF-8 JSON.
    return output_path


def _parse_args() -> argparse.Namespace:
    # Minimal CLI so Step 2 runs cleanly with `python -m token_lens.structured_outputs --save`.
    parser = argparse.ArgumentParser(description="Step 2: Structured Outputs Benchmark (Ollama)")
    parser.add_argument("--model", default=None, help="Ollama model tag (defaults to settings)")
    parser.add_argument("--max-retries", type=int, default=3, help="Max attempts for pydantic_retry.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/structured_step2.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()  # Parse CLI flags.
    with OllamaClient() as client:  # Guarantee clean HTTP socket shutdown.
        model = args.model or client.settings.ollama_model  # Resolve effective model tag.
        print(f"=== Step 2: Structured Outputs Lab ({model}) ===\n")

        report = run_benchmark(client, model=model, max_retries=args.max_retries)  # Run all 3 strategies.

        print(f"{'Strategy':<16} {'Pass Rate':<12} {'Avg Attempts':<14} {'Avg Latency (ms)':<16}")
        print("-" * 60)
        for s in report.summaries:
            print(
                f"{s.strategy:<16} {s.passed}/{s.total} ({s.pass_rate * 100:5.1f}%)  "
                f"{s.mean_attempts:<14.2f} {s.mean_latency_ms:<16.1f}"
            )

        print("\n--- Per-Case Details ---")
        for o in report.outcomes:
            status = "PASS" if o.valid else "FAIL"  # Clear pass/fail tag.
            print(f"[case {o.case_index} | {o.strategy:<14}] {status} | attempts={o.attempts} | {o.latency_ms:.1f} ms")
            if o.error:
                first_line = o.error.splitlines()[0]  # Keep error summary concise in terminal output.
                print(f"    error: {first_line}")

        if args.save:
            out = save_report(report, Path("results/structured_step2.json"))
            print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
