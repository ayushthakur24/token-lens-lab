"""Step 3: Context-window benchmarks — lost-in-the-middle & KV/prefix caching."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser with zero external dependencies.
import time  # Monotonic high-resolution clock for latency benchmarking.
from collections.abc import Sequence  # Accept any ordered sequence of positions/docs.
from pathlib import Path  # Cross-platform filesystem paths for saving JSON reports.

from pydantic import BaseModel, Field  # Typed benchmark results and clean JSON export.

from token_lens.client import GenerationOptions, OllamaClient  # Our raw httpx Ollama wrapper.

# Default unique fact ("needle") buried inside distractor documents. Choosing an
# arbitrary alphanumeric token prevents the model from guessing it from pretraining.
DEFAULT_NEEDLE = "Project Aurora's secret launch codename is AMBER-742."
DEFAULT_EXPECTED = "AMBER-742"  # Exact substring checked for retrieval accuracy.
DEFAULT_QUESTION = "What is Project Aurora's secret launch codename? Reply with only the codename."

# Standard relative positions across the context window. Comparing start (0.0),
# middle (0.5), and end (1.0) highlights the classic U-shaped attention recall curve.
DEFAULT_POSITIONS: list[float] = [0.0, 0.25, 0.5, 0.75, 1.0]

# Short, plausible distractor passages that occupy context tokens without sharing
# the exact target codename. Repeating varied operational notes forces attention to
# scan the full prompt rather than relying on an obvious lexical outlier.
_DISTRACTOR_TEMPLATES: tuple[str, ...] = (
    "Memo {i}: The staging database backup completed at 02:14 UTC with checksum verified.",
    "Memo {i}: Support team rotated on-call escalation schedules for the EMEA region.",
    "Memo {i}: Frontend bundle size decreased by 4.2 percent after removing unused polyfills.",
    "Memo {i}: Finance closed Q3 cloud spend reconciliation with no budget variance.",
    "Memo {i}: Load balancer health checks shifted from TCP ping to HTTP /ready endpoint.",
    "Memo {i}: Documentation team archived legacy v1 API references under /docs/archive.",
)


# Builds a deterministic list of distractor passages and inserts the needle at the
# exact index corresponding to `position` in [0.0, 1.0]. Deterministic generation
# guarantees that only the needle's position changes between test runs.
def build_haystack_prompt(
    *,
    num_docs: int = 12,  # Total number of distractor memos surrounding the needle.
    position: float = 0.5,  # Relative insertion point: 0.0 = start, 0.5 = middle, 1.0 = end.
    needle: str = DEFAULT_NEEDLE,  # Target fact to retrieve.
    question: str = DEFAULT_QUESTION,  # Extraction query placed at the end of the prompt.
) -> str:
    """Create a needle-in-a-haystack prompt with ``needle`` at ``position``."""
    if not (0.0 <= position <= 1.0):
        raise ValueError("position must be between 0.0 and 1.0")  # Guard invalid fractions.
    if num_docs < 1:
        raise ValueError("num_docs must be >= 1")  # Need at least one distractor doc.

    docs = [
        _DISTRACTOR_TEMPLATES[i % len(_DISTRACTOR_TEMPLATES)].format(i=i + 1)
        for i in range(num_docs)
    ]  # Deterministic list of distractor memos.
    insert_idx = round(position * len(docs))  # Map [0.0, 1.0] to insertion index [0, num_docs].
    docs.insert(insert_idx, f"Memo NOTE: {needle}")  # Place the needle inside the haystack.

    context_block = "\n".join(docs)  # Join all memos into one continuous context window.
    return (
        "Read the internal memos below and answer the question strictly from them.\n\n"
        f"{context_block}\n\n"
        f"Question: {question}"
    )


# Records retrieval accuracy and timing for a single needle position inside the context.
class NeedleResult(BaseModel):
    """Outcome for one lost-in-the-middle position test."""

    position: float  # Relative insertion fraction (0.0 to 1.0).
    num_docs: int  # Number of distractor memos used.
    hit: bool  # True if the expected answer substring appeared in the output.
    latency_ms: float  # Wall-clock latency in milliseconds.
    prompt_tokens: int | None = None  # Prompt tokens processed by Ollama.
    answer: str  # Raw model reply (stripped).


# Records prompt token counts, KV-cache hits, and latency for one prefix-caching trial.
# Ollama reports `prompt_eval_cached_count`, which directly reveals how many prefix
# tokens skipped recomputation thanks to KV caching.
class CacheTrial(BaseModel):
    """Outcome for one KV/prefix cache measurement."""

    label: str  # Descriptive phase: "cold_prefix", "warm_prefix", or "invalidated_prefix".
    latency_ms: float  # Wall-clock request duration in milliseconds.
    prompt_tokens: int | None = None  # Total prompt tokens reported by Ollama.
    cached_tokens: int | None = None  # Prompt tokens served from the KV prefix cache.
    cache_hit_ratio: float | None = None  # cached_tokens / prompt_tokens in [0.0, 1.0].


# Top-level JSON report saved to results/context_step3.json when --save is passed.
class ContextReport(BaseModel):
    """Combined Step 3 benchmark report."""

    model: str  # Ollama model tag benchmarked.
    needle_results: list[NeedleResult] = Field(default_factory=list)  # Lost-in-the-middle rows.
    needle_hit_rate: float = 0.0  # Fraction of positions answered correctly.
    cache_trials: list[CacheTrial] = Field(default_factory=list)  # KV/prefix cache rows.
    warm_vs_cold_speedup: float | None = None  # cold_latency / warm_latency (>1.0 means faster).


# Learned from Step 2: the very first request to Ollama pays cold model-load latency
# (often 10-40s), which heavily skews benchmark averages. Sending a tiny 1-token warmup
# call before starting any timers guarantees fair latency comparisons.
def warmup_model(client: OllamaClient, *, model: str | None = None) -> None:
    """Send a minimal 1-token request so model weights are warm before timing."""
    client.generate(
        "ok",
        model=model,
        options=GenerationOptions(temperature=0.0, num_predict=1, seed=42),  # Minimal compute.
    )


# Evaluates recall across multiple relative positions (start, early, middle, late, end).
# Using greedy decoding (temperature=0.0) isolates positional attention effects from
# random sampling noise.
def run_lost_in_the_middle(
    client: OllamaClient,  # Active Ollama client.
    *,
    model: str | None = None,  # Optional model override.
    num_docs: int = 12,  # Number of distractor memos.
    positions: Sequence[float] = DEFAULT_POSITIONS,  # Insertion points to sweep.
    needle: str = DEFAULT_NEEDLE,  # Target fact inserted into the haystack.
    expected: str = DEFAULT_EXPECTED,  # Substring required for a hit.
    question: str = DEFAULT_QUESTION,  # Query appended after the haystack.
) -> list[NeedleResult]:
    """Measure retrieval accuracy when burying a target fact at different positions."""
    results: list[NeedleResult] = []  # Collect one NeedleResult per position.
    for pos in positions:
        prompt = build_haystack_prompt(
            num_docs=num_docs,
            position=pos,
            needle=needle,
            question=question,
        )
        start = time.perf_counter()  # Start wall-clock timer after warmup.
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=0.0, num_predict=24, seed=42),  # Deterministic short answer.
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0  # Elapsed time in milliseconds.
        answer = res.response.strip()  # Trim whitespace/newlines from completion.
        hit = expected.lower() in answer.lower()  # Case-insensitive exact substring match.
        results.append(
            NeedleResult(
                position=pos,
                num_docs=num_docs,
                hit=hit,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens=res.prompt_eval_count,
                answer=answer,
            )
        )
    return results


# Generates a long, deterministic shared prefix (~350-450 tokens) to simulate a system
# prompt, policy handbook, or few-shot block that stays constant across requests.
def build_shared_prefix(repeats: int = 8) -> str:
    """Create a long repeatable reference prefix for KV/prefix cache testing."""
    paragraph = (
        "Engineering Handbook Policy: All production services must emit structured JSON "
        "logs with correlation IDs, enforce timeouts on every outbound HTTP call, expose "
        "readiness probes separate from liveness probes, and maintain automated rollback "
        "runbooks tested quarterly. Deployments require passing unit tests and staged "
        "canary verification before full traffic cutover."
    )
    return "\n\n".join(f"Section {i + 1}. {paragraph}" for i in range(repeats))


# Demonstrates the mechanics of Transformer KV/prefix caching in three calls:
# 1. `cold_prefix`: brand-new long prefix -> low/zero cache hits, full prompt prefill.
# 2. `warm_prefix`: identical prefix + new question -> high cache hit ratio, faster TTFT.
# 3. `invalidated_prefix`: 1-line edit at the very START of the prefix -> breaks prefix
#    matching from token 0 onward, forcing full recomputation again. This is why prompt
#    engineering puts static instructions first and dynamic data last.
def run_prefix_cache_benchmark(
    client: OllamaClient,  # Active Ollama client.
    *,
    model: str | None = None,  # Optional model override.
    prefix_repeats: int = 8,  # Controls how long the shared prefix is.
) -> tuple[list[CacheTrial], float | None]:
    """Compare cold, warm (reused), and start-invalidated prefix prompt evaluations."""
    shared_prefix = build_shared_prefix(repeats=prefix_repeats)  # Static reference text.
    cases = [
        (
            "cold_prefix",
            f"{shared_prefix}\n\nQuestion: Summarize the logging rule in one sentence.",
        ),
        (
            "warm_prefix",
            f"{shared_prefix}\n\nQuestion: Summarize the deployment rule in one sentence.",
        ),
        (
            "invalidated_prefix",
            f"[REVISION 2026-B]\n{shared_prefix}\n\nQuestion: Summarize the probe rule in one sentence.",
        ),
    ]

    trials: list[CacheTrial] = []  # Store metrics for all 3 cache states.
    for label, prompt in cases:
        start = time.perf_counter()  # Start timer for this call.
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=0.0, num_predict=24, seed=42),  # Short fixed cap isolates prefill.
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0  # Convert seconds to milliseconds.
        total_tok = res.prompt_eval_count  # Total tokens in the prompt.
        cached_tok = res.prompt_eval_cached_count  # Tokens served from KV cache (if reported).
        ratio = (
            round(cached_tok / total_tok, 4)
            if total_tok and cached_tok is not None
            else None
        )
        trials.append(
            CacheTrial(
                label=label,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens=total_tok,
                cached_tokens=cached_tok,
                cache_hit_ratio=ratio,
            )
        )

    cold_ms = trials[0].latency_ms  # Baseline cold prefill latency.
    warm_ms = trials[1].latency_ms  # Reused prefix latency.
    speedup = round(cold_ms / warm_ms, 2) if warm_ms > 0 else None  # >1.0 indicates cache speedup.
    return trials, speedup


# Persists the combined Step 3 report to disk as formatted JSON.
def save_report(report: ContextReport, output_path: Path) -> Path:
    """Write the Step 3 benchmark report as UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure results/ exists.
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")  # Pretty-print JSON.
    return output_path


def _parse_args() -> argparse.Namespace:
    # Minimal CLI so Step 3 runs cleanly with `python -m token_lens.context_lab --save`.
    parser = argparse.ArgumentParser(description="Step 3: Context Window & KV Cache Lab (Ollama)")
    parser.add_argument("--model", default=None, help="Ollama model tag (defaults to settings)")
    parser.add_argument("--num-docs", type=int, default=12, help="Number of distractor memos in haystack.")
    parser.add_argument("--prefix-repeats", type=int, default=8, help="Repeats for shared prefix length.")
    parser.add_argument("--skip-warmup", action="store_true", help="Skip the initial warmup call.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/context_step3.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()  # Parse CLI options.
    with OllamaClient() as client:  # Ensure sockets close cleanly on exit.
        model = args.model or client.settings.ollama_model  # Resolve effective model tag.
        print(f"=== Step 3: Context Window & KV Cache Lab ({model}) ===\n")

        if not args.skip_warmup:
            print("Warming up model (excluded from timings)...")
            warmup_model(client, model=model)  # Avoid cold-start bias seen in Step 2.

        print("\n--- Lost-in-the-Middle Retrieval ---")
        needle_results = run_lost_in_the_middle(client, model=model, num_docs=args.num_docs)
        for r in needle_results:
            status = "HIT " if r.hit else "MISS"
            print(
                f"  pos={r.position:4.2f} | {status} | tokens={r.prompt_tokens} | "
                f"{r.latency_ms:6.1f} ms | answer={r.answer!r}"
            )
        hit_rate = round(sum(1 for r in needle_results if r.hit) / len(needle_results), 4)
        print(f"  Overall hit rate: {hit_rate * 100:.1f}%")

        print("\n--- KV / Prefix Cache Benchmark ---")
        cache_trials, speedup = run_prefix_cache_benchmark(
            client, model=model, prefix_repeats=args.prefix_repeats
        )
        for t in cache_trials:
            ratio_str = f"{t.cache_hit_ratio * 100:5.1f}%" if t.cache_hit_ratio is not None else "  n/a"
            print(
                f"  {t.label:<20} | prompt={t.prompt_tokens} | cached={t.cached_tokens} "
                f"({ratio_str}) | {t.latency_ms:6.1f} ms"
            )
        if speedup is not None:
            print(f"  Warm vs cold speedup: {speedup:.2f}x")

        if args.save:
            report = ContextReport(
                model=model,
                needle_results=needle_results,
                needle_hit_rate=hit_rate,
                cache_trials=cache_trials,
                warm_vs_cold_speedup=speedup,
            )
            out = save_report(report, Path("results/context_step3.json"))
            print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
