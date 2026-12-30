"""Step 1: Next-token prediction, sampling sweeps, logprobs, entropy & perplexity."""

from __future__ import annotations  # Enable modern type annotation syntax.

import argparse  # Standard-library CLI flag parser (zero extra dependencies).
import math  # exp() and log() for converting between logprobs, probabilities, and entropy.
from collections.abc import Sequence  # Accept lists, tuples, or any ordered numeric sequence.
from pathlib import Path  # Cross-platform path handling for Windows/macOS/Linux.

from pydantic import BaseModel, Field  # Typed report models with clean JSON serialization.

from token_lens.client import GenerationOptions, OllamaClient  # Our thin Ollama HTTP client.


# LLMs work in log-probability space internally because multiplying tiny probabilities
# across thousands of tokens underflows floating-point precision. Exponentiating converts
# a single token's natural log-probability back into a human-readable probability in [0, 1].
def logprob_to_prob(logprob: float) -> float:
    """Convert a natural-log probability to probability in [0, 1]."""
    return math.exp(logprob)  # p = e^(ln(p)).


# Shannon entropy quantifies how "spread out" or uncertain the model's next-token
# distribution is. Low entropy (~0.3 nats for "capital of France is") means one token
# dominates; high entropy means several tokens compete, so temperature/top-p matter more.
def shannon_entropy_nats(logprobs: Sequence[float], *, renormalize: bool = True) -> float:
    """Compute Shannon entropy H = -sum(p * ln(p)) in nats from candidate logprobs.

    When using truncated top-k logprobs, the probabilities usually sum to < 1.
    If ``renormalize=True``, the distribution is normalized over the provided
    candidates first so H reflects uncertainty among the top-k tokens.
    """
    if not logprobs:
        return 0.0  # Empty input carries no uncertainty.

    probs = [math.exp(lp) for lp in logprobs]  # Convert each logprob to linear probability.
    total = sum(probs)  # Sum of probabilities captured by the top-k slice.
    if total <= 0.0:
        return 0.0  # Guard against extreme numerical underflow.

    if renormalize:
        # Scale top-k probabilities so they sum to 1 before computing -sum(p * ln(p)).
        probs = [p / total for p in probs]

    return -sum(p * math.log(p) for p in probs if p > 0.0)  # Shannon entropy in nats.


# Perplexity is the standard sequence-level measure of how "surprised" a model was by
# the tokens it actually emitted. Lower perplexity means higher confidence (e.g. greedy
# decoding stays near 1.4), while higher temperature samples rarer tokens and raises it.
def perplexity_from_logprobs(token_logprobs: Sequence[float]) -> float:
    """Compute sequence perplexity exp(-mean(logprob))."""
    if not token_logprobs:
        raise ValueError("token_logprobs must not be empty")  # Fail loudly on missing data.
    mean_nll = -sum(token_logprobs) / len(token_logprobs)  # Mean negative log-likelihood.
    return math.exp(mean_nll)  # Convert NLL back to effective branching factor (perplexity).


# Bundles a human-readable label with its GenerationOptions so we can compare greedy,
# low-temperature, balanced nucleus, and high-temperature sampling on the same prompt.
class SweepPreset(BaseModel):
    """Named sampling configuration for side-by-side comparison."""

    name: str  # Short label shown in terminal output and JSON reports.
    options: GenerationOptions  # Exact sampling parameters sent to Ollama.


# Fixed seed=42 isolates the effect of temperature/top_p/top_k changes, and num_predict=32
# keeps local runs snappy while showing clear lexical divergence across presets.
DEFAULT_PRESETS: list[SweepPreset] = [
    SweepPreset(
        name="greedy",  # Always picks the single highest-probability token (argmax).
        options=GenerationOptions(temperature=0.0, num_predict=32, seed=42),
    ),
    SweepPreset(
        name="low_temp",  # Sharp distribution; minor wording variation near greedy.
        options=GenerationOptions(temperature=0.2, top_p=0.9, num_predict=32, seed=42),
    ),
    SweepPreset(
        name="balanced",  # Common default: mild randomness truncated to top 90% mass.
        options=GenerationOptions(temperature=0.7, top_p=0.9, num_predict=32, seed=42),
    ),
    SweepPreset(
        name="creative",  # Flattens logits (temp>1) while top_k/top_p cap the tail.
        options=GenerationOptions(temperature=1.3, top_k=40, top_p=0.95, num_predict=32, seed=42),
    ),
]


# Structured snapshot of a single next-token prediction step for easy inspection and saving.
class NextTokenSnapshot(BaseModel):
    """Summary of the next-token distribution for a single prompt."""

    prompt: str  # Input prompt evaluated.
    chosen_token: str  # Token emitted at step 0.
    chosen_prob: float  # Probability assigned to chosen_token.
    top_k_mass: float  # Total probability mass captured by the top-k candidates (<= 1.0).
    entropy_nats: float  # Renormalized Shannon entropy across those candidates.
    candidates: list[dict[str, float | str]] = Field(default_factory=list)  # Ordered candidate rows.


# Structured summary of one preset run in the sampling sweep.
class SweepEntry(BaseModel):
    """Output and certainty metrics for one preset run."""

    preset: str  # Preset name (e.g. "greedy", "creative").
    options: dict[str, int | float]  # Exact options dict actually transmitted to Ollama.
    response: str  # Stripped completion text.
    token_count: int  # Number of tokens generated.
    mean_entropy_nats: float | None = None  # Average per-step entropy across the generation.
    perplexity: float | None = None  # Sequence perplexity of the chosen tokens.


# Top-level report serialized to results/sampling_step1.json when --save is passed.
class SamplingReport(BaseModel):
    """Full Step 1 experiment report suitable for saving to JSON."""

    model: str  # Ollama model tag used for the run.
    next_token_snapshot: NextTokenSnapshot | None = None  # Single-step distribution check.
    sweep_prompt: str  # Shared prompt fed to every preset.
    sweep_results: list[SweepEntry] = Field(default_factory=list)  # One row per preset.


# Asking for num_predict=1 with temperature=0 gives us a clean microscope on the model's
# raw next-token beliefs before multi-step generation drifts down different paths.
def inspect_next_token_distribution(
    client: OllamaClient,  # Active Ollama client.
    prompt: str,  # Prefix whose next token we want to inspect.
    *,
    model: str | None = None,  # Optional model override.
    top_logprobs: int = 8,  # How many runner-up tokens to display.
) -> NextTokenSnapshot:
    """Ask Ollama for 1 token with top-k logprobs and compute entropy."""
    result = client.generate(
        prompt,
        model=model,
        options=GenerationOptions(temperature=0.0, num_predict=1, seed=42),  # Force 1 greedy step.
        logprobs=True,  # Ask Ollama to emit logprobs.
        top_logprobs=top_logprobs,  # Include top-k alternatives for this step.
    )
    if not result.logprobs:
        raise RuntimeError(
            f"Model {result.model!r} did not return logprobs. "
            "Ensure Ollama >= 0.12 and the model supports /api/generate logprobs."
        )

    step = result.logprobs[0]  # Inspect the single generated token step.
    candidate_lps = [c.logprob for c in step.top_logprobs] or [step.logprob]  # Fallback to chosen only.
    candidate_probs = [logprob_to_prob(lp) for lp in candidate_lps]  # Convert to probabilities.
    top_k_mass = min(sum(candidate_probs), 1.0)  # Clamp tiny float rounding above 1.0.
    entropy = shannon_entropy_nats(candidate_lps, renormalize=True)  # Compute step uncertainty.

    candidates = (
        [
            {
                "token": c.token,  # Candidate token text.
                "logprob": round(c.logprob, 4),  # Rounded for readable JSON/tables.
                "prob": round(logprob_to_prob(c.logprob), 4),  # Linear probability in [0, 1].
            }
            for c in step.top_logprobs
        ]
        if step.top_logprobs
        else [
            {
                "token": step.token,
                "logprob": round(step.logprob, 4),
                "prob": round(logprob_to_prob(step.logprob), 4),
            }
        ]
    )

    return NextTokenSnapshot(
        prompt=prompt,
        chosen_token=step.token,
        chosen_prob=round(logprob_to_prob(step.logprob), 4),
        top_k_mass=round(top_k_mass, 4),
        entropy_nats=round(entropy, 4),
        candidates=candidates,
    )


# Runs the exact same prompt through each preset so we can observe directly how raising
# temperature or widening top_p/top_k changes both phrasing diversity and sequence perplexity.
def run_sampling_sweep(
    client: OllamaClient,  # Active Ollama client.
    prompt: str,  # Shared prompt for fair side-by-side comparison.
    *,
    model: str | None = None,  # Optional model override.
    presets: Sequence[SweepPreset] = DEFAULT_PRESETS,  # Presets to sweep over.
    top_logprobs: int = 5,  # Top-k candidates per step for entropy estimation.
) -> list[SweepEntry]:
    """Run the same prompt across temperature / top_p / top_k presets."""
    entries: list[SweepEntry] = []  # Collect one SweepEntry per preset.
    for preset in presets:
        res = client.generate(
            prompt,
            model=model,
            options=preset.options,
            logprobs=True,
            top_logprobs=top_logprobs,
        )
        chosen_lps = [t.logprob for t in res.logprobs]  # Logprobs of emitted tokens.
        step_entropies = [
            shannon_entropy_nats([c.logprob for c in t.top_logprobs] or [t.logprob])
            for t in res.logprobs
        ]  # Per-step uncertainty across the whole sequence.
        entries.append(
            SweepEntry(
                preset=preset.name,
                options=preset.options.to_ollama_dict(),
                response=res.response.strip(),
                token_count=len(res.logprobs) or (res.eval_count or 0),
                mean_entropy_nats=(
                    round(sum(step_entropies) / len(step_entropies), 4)
                    if step_entropies
                    else None
                ),
                perplexity=(
                    round(perplexity_from_logprobs(chosen_lps), 4)
                    if chosen_lps
                    else None
                ),
            )
        )
    return entries


# Plain ASCII bars work in every Windows PowerShell terminal with zero extra plotting libs.
def format_ascii_distribution(snapshot: NextTokenSnapshot, bar_width: int = 30) -> str:
    """Render top-k candidate probabilities as a readable ASCII bar chart."""
    lines = [
        f"Prompt: {snapshot.prompt!r}",  # Header showing exact input prompt.
        f"Chosen: {snapshot.chosen_token!r} (p={snapshot.chosen_prob:.4f}) | "
        f"top-k mass={snapshot.top_k_mass:.4f} | entropy={snapshot.entropy_nats:.4f} nats",
        "",  # Blank line separating header from candidate bars.
    ]
    for c in snapshot.candidates:
        prob = float(c["prob"])  # Cast typed dict value to float.
        filled = round(prob * bar_width)  # Number of '#' characters proportional to probability.
        bar = "#" * filled + "." * (bar_width - filled)  # Fixed-width ASCII progress bar.
        tok = repr(str(c["token"]))  # repr() makes leading spaces and newlines visible.
        lines.append(f"  {tok:<16} [{bar}] {prob * 100:5.1f}%  (logp={c['logprob']:>7.4f})")
    return "\n".join(lines)


# Writes the validated Pydantic report to results/ so we can track benchmarks over time.
def save_report(report: SamplingReport, output_path: Path) -> Path:
    """Persist report JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Create results/ if missing.
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")  # Pretty UTF-8 JSON.
    return output_path


def _parse_args() -> argparse.Namespace:
    # Keep flags minimal so running `python -m token_lens.sampling_lab --save` works out of the box.
    parser = argparse.ArgumentParser(description="Step 1: Sampling & Logprobs Lab (Ollama)")
    parser.add_argument("--model", default=None, help="Ollama model tag (defaults to settings)")
    parser.add_argument(
        "--dist-prompt",
        default="The capital of France is",
        help="Prompt for single next-token probability inspection.",
    )
    parser.add_argument(
        "--prompt",
        default="Write one vivid sentence describing a rainy night in Tokyo.",
        help="Prompt used for the temperature / top_p / top_k sweep.",
    )
    parser.add_argument(
        "--top-logprobs",
        type=int,
        default=8,
        help="Number of top candidate tokens to request per step.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save JSON report to results/sampling_step1.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()  # Parse CLI arguments.
    with OllamaClient() as client:  # Ensure HTTP connection closes cleanly on exit.
        model = args.model or client.settings.ollama_model  # Resolve effective model tag.
        print(f"=== Step 1: Sampling & Logprobs Lab ({model}) ===\n")

        snapshot = inspect_next_token_distribution(
            client,
            args.dist_prompt,
            model=model,
            top_logprobs=args.top_logprobs,
        )
        print(format_ascii_distribution(snapshot))
        print("\n--- Sampling Sweep ---")

        sweep = run_sampling_sweep(
            client,
            args.prompt,
            model=model,
            top_logprobs=min(args.top_logprobs, 5),
        )
        for entry in sweep:
            print(
                f"\n[{entry.preset}] options={entry.options} | "
                f"tokens={entry.token_count} | ppl={entry.perplexity} | "
                f"mean_H={entry.mean_entropy_nats} nats"
            )
            print(f"  {entry.response}")

        if args.save:
            report = SamplingReport(
                model=model,
                next_token_snapshot=snapshot,
                sweep_prompt=args.prompt,
                sweep_results=sweep,
            )
            out = save_report(report, Path("results/sampling_step1.json"))
            print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
