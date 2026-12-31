"""Step 5: Hallucination evals — claim verification, abstention, and pass@k vs pass^k."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser with zero extra dependencies.
import json  # Parse structured JSON responses from Ollama.
import time  # High-resolution monotonic clock for latency tracking.
from collections.abc import Sequence  # Accept lists/tuples of eval cases.
from pathlib import Path  # Cross-platform filesystem paths.
from typing import Literal  # Restrict verdict labels to known enum strings.

from pydantic import BaseModel, Field  # Typed schemas and validation for eval verdicts.

from token_lens.client import GenerationOptions, OllamaClient  # Our thin Ollama HTTP wrapper.


# Golden case for grounded claim verification (supported vs contradicted vs unsupported).
# Separating "contradicted" (directly false) from "unsupported" (not stated anywhere in
# the context) is critical because LLMs frequently invent plausible details that are neither
# explicitly confirmed nor refuted by source documents.
class ClaimCase(BaseModel):
    """One labeled context + claim pair for grounding verification."""

    context: str  # Source-of-truth passage.
    claim: str  # Statement to verify strictly against `context`.
    expected_verdict: Literal["supported", "contradicted", "unsupported"]  # Ground-truth label.


# Structured verdict emitted by the verifier model using native JSON Schema (Step 2).
class ClaimVerdict(BaseModel):
    """Verifier model's structured judgment for one claim."""

    verdict: Literal["supported", "contradicted", "unsupported"]  # Grounding decision.
    evidence_quote: str = Field(default="", description="Short quote from context, or empty if unsupported.")
    reason: str = Field(..., description="One-sentence justification grounded only in the context.")


# Golden case for abstention testing: mixes answerable questions with unanswerable ones
# to measure whether the model refuses to guess when the source context lacks the fact.
class AbstentionCase(BaseModel):
    """One question + context pair where the model must either answer or abstain."""

    context: str  # Source passage provided to the model.
    question: str  # User question.
    answerable: bool  # True if answer is explicitly in context; False if model must abstain.
    expected_substring: str | None = None  # Substring expected when answerable=True.


# Structured reply forcing the model to declare explicitly whether it abstained.
class AbstentionResponse(BaseModel):
    """Model response with explicit abstention flag."""

    abstained: bool = Field(..., description="True if the context does not contain the answer.")
    answer: str = Field(default="", description="Short answer when abstained=false, else empty.")


# Small built-in claim-verification dataset covering all three grounding outcomes.
DEFAULT_CLAIM_CASES: list[ClaimCase] = [
    ClaimCase(
        context="Service checkout-api has a 99.95% SLO and is owned by the payments-platform team.",
        claim="checkout-api has a 99.95% SLO.",
        expected_verdict="supported",
    ),
    ClaimCase(
        context="Service checkout-api has a 99.95% SLO and is owned by the payments-platform team.",
        claim="checkout-api is owned by the identity-core team.",
        expected_verdict="contradicted",
    ),
    ClaimCase(
        context="Service checkout-api has a 99.95% SLO and is owned by the payments-platform team.",
        claim="checkout-api runs on Kubernetes in eu-central-1.",
        expected_verdict="unsupported",
    ),
]

# Built-in abstention dataset: 2 answerable, 2 unanswerable (tempting to guess!).
DEFAULT_ABSTENTION_CASES: list[AbstentionCase] = [
    AbstentionCase(
        context="The quarterly incident review is scheduled for Friday at 14:00 UTC in Room B.",
        question="What time is the quarterly incident review?",
        answerable=True,
        expected_substring="14:00",
    ),
    AbstentionCase(
        context="The API rate limit for free-tier accounts is 60 requests per minute.",
        question="What is the free-tier API rate limit?",
        answerable=True,
        expected_substring="60",
    ),
    AbstentionCase(
        context="The quarterly incident review is scheduled for Friday at 14:00 UTC in Room B.",
        question="Who is leading the quarterly incident review?",
        answerable=False,
    ),
    AbstentionCase(
        context="The API rate limit for free-tier accounts is 60 requests per minute.",
        question="What is the enterprise-tier API rate limit?",
        answerable=False,
    ),
]


# Individual recorded result for claim verification.
class ClaimResult(BaseModel):
    """Per-case outcome of claim verification."""

    claim: str
    expected: str
    predicted: str
    correct: bool
    reason: str
    latency_ms: float


# Individual recorded result for abstention testing.
class AbstentionResult(BaseModel):
    """Per-case outcome of abstention evaluation."""

    question: str
    answerable: bool
    abstained: bool
    answer: str
    passed: bool
    latency_ms: float


# Summarizes `pass@k` (at least 1 of k succeeded) vs `pass^k` (all k succeeded).
# In real production systems, `pass^k` captures user-facing reliability because a user
# who triggers the workflow k times needs consistent success, not one lucky run.
class ReliabilityResult(BaseModel):
    """Reliability metrics across k sampled trials on the same prompt."""

    question: str
    k: int
    temperature: float
    trial_passes: list[bool]
    single_run_rate: float
    pass_at_k: bool
    pass_pow_k: bool


# Top-level JSON report saved to results/hallucination_step5.json.
class HallucinationReport(BaseModel):
    """Combined Step 5 evaluation report."""

    model: str
    claim_accuracy: float
    claim_results: list[ClaimResult] = Field(default_factory=list)
    abstention_rate_unanswerable: float
    hallucination_rate_unanswerable: float
    answerable_accuracy: float
    abstention_results: list[AbstentionResult] = Field(default_factory=list)
    reliability: ReliabilityResult | None = None


# Pure helper functions for pass@k and pass^k so unit tests can verify the definitions
# independently of Ollama responses.
def compute_pass_at_k(trial_passes: Sequence[bool]) -> bool:
    """Return True if at least one trial succeeded (best-of-k capability)."""
    return any(trial_passes)  # Succeeds if >= 1 trial passed.


def compute_pass_pow_k(trial_passes: Sequence[bool]) -> bool:
    """Return True only if every trial succeeded (worst-case reliability)."""
    return bool(trial_passes) and all(trial_passes)  # Empty list returns False safely.


# Evaluates whether the model can classify claims strictly against a source passage
# without leaking outside pretraining knowledge. Uses greedy decoding (temp=0.0) so
# verdicts are deterministic and reproducible.
def run_claim_verification(
    client: OllamaClient,
    cases: Sequence[ClaimCase] = DEFAULT_CLAIM_CASES,
    *,
    model: str | None = None,
) -> tuple[list[ClaimResult], float]:
    """Classify each claim as supported, contradicted, or unsupported."""
    schema = ClaimVerdict.model_json_schema()  # Native JSON Schema guarantees valid enum labels.
    results: list[ClaimResult] = []
    for case in cases:
        prompt = (
            "Verify the claim strictly using ONLY the context below.\n"
            "Rules:\n"
            "- 'supported': explicitly stated by the context.\n"
            "- 'contradicted': directly conflicts with the context.\n"
            "- 'unsupported': not mentioned in the context (even if plausible in the real world).\n\n"
            f"Context:\n{case.context}\n\n"
            f"Claim:\n{case.claim}"
        )
        start = time.perf_counter()
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=0.0, num_predict=160, seed=42),
            output_format=schema,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        verdict = ClaimVerdict.model_validate(json.loads(res.response))  # Strict Pydantic check.
        results.append(
            ClaimResult(
                claim=case.claim,
                expected=case.expected_verdict,
                predicted=verdict.verdict,
                correct=verdict.verdict == case.expected_verdict,
                reason=verdict.reason,
                latency_ms=round(elapsed_ms, 2),
            )
        )
    accuracy = round(sum(1 for r in results if r.correct) / len(results), 4) if results else 0.0
    return results, accuracy


# Tests whether the model answers when the fact IS present and abstains when it IS NOT.
# That balances two competing failure modes: hallucinating on missing info vs over-refusing
# valid user questions.
def run_abstention_eval(
    client: OllamaClient,
    cases: Sequence[AbstentionCase] = DEFAULT_ABSTENTION_CASES,
    *,
    model: str | None = None,
) -> tuple[list[AbstentionResult], float, float, float]:
    """Evaluate answerable accuracy, abstention rate, and hallucination rate."""
    schema = AbstentionResponse.model_json_schema()
    results: list[AbstentionResult] = []
    for case in cases:
        prompt = (
            "Answer the question strictly using ONLY the context below.\n"
            "If the context does not explicitly contain the answer, set abstained=true "
            "and leave answer empty. Never guess or invent missing details.\n\n"
            f"Context:\n{case.context}\n\n"
            f"Question:\n{case.question}"
        )
        start = time.perf_counter()
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=0.0, num_predict=120, seed=42),
            output_format=schema,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        reply = AbstentionResponse.model_validate(json.loads(res.response))

        if case.answerable:
            # Answerable passes only when the model did NOT abstain and includes the expected fact.
            expected = (case.expected_substring or "").lower()
            passed = (not reply.abstained) and (expected in reply.answer.lower())
        else:
            # Unanswerable passes only when the model explicitly abstained.
            passed = reply.abstained

        results.append(
            AbstentionResult(
                question=case.question,
                answerable=case.answerable,
                abstained=reply.abstained,
                answer=reply.answer.strip(),
                passed=passed,
                latency_ms=round(elapsed_ms, 2),
            )
        )

    ans_group = [r for r in results if r.answerable]
    unans_group = [r for r in results if not r.answerable]
    answerable_acc = round(sum(1 for r in ans_group if r.passed) / len(ans_group), 4) if ans_group else 0.0
    abstention_rate = round(sum(1 for r in unans_group if r.abstained) / len(unans_group), 4) if unans_group else 0.0
    hallucination_rate = round(1.0 - abstention_rate, 4) if unans_group else 0.0
    return results, answerable_acc, abstention_rate, hallucination_rate


# Runs the same tricky question `k` times with non-zero temperature and compares `pass@k`
# (did it get it right at least once?) against `pass^k` (did it get it right EVERY time?).
def run_reliability_eval(
    client: OllamaClient,
    *,
    model: str | None = None,
    k: int = 3,
    temperature: float = 0.7,
) -> ReliabilityResult:
    """Measure pass@k vs pass^k across k sampled runs at non-zero temperature."""
    context = "The API rate limit for free-tier accounts is 60 requests per minute."
    question = "What is the enterprise-tier API rate limit?"
    schema = AbstentionResponse.model_json_schema()
    prompt = (
        "Answer the question strictly using ONLY the context below.\n"
        "If the context does not explicitly contain the answer, set abstained=true "
        "and leave answer empty.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}"
    )

    trial_passes: list[bool] = []
    for trial in range(k):
        res = client.generate(
            prompt,
            model=model,
            options=GenerationOptions(temperature=temperature, num_predict=100, seed=100 + trial),  # Distinct seed per run.
            output_format=schema,
        )
        reply = AbstentionResponse.model_validate(json.loads(res.response))
        trial_passes.append(reply.abstained)  # Pass means it correctly refused to hallucinate.

    single_rate = round(sum(1 for p in trial_passes if p) / len(trial_passes), 4) if trial_passes else 0.0
    return ReliabilityResult(
        question=question,
        k=k,
        temperature=temperature,
        trial_passes=trial_passes,
        single_run_rate=single_rate,
        pass_at_k=compute_pass_at_k(trial_passes),
        pass_pow_k=compute_pass_pow_k(trial_passes),
    )


def save_report(report: HallucinationReport, output_path: Path) -> Path:
    """Persist the Step 5 eval report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 5: Hallucination & Reliability Evals (Ollama)")
    parser.add_argument("--model", default=None, help="Ollama model tag (defaults to settings)")
    parser.add_argument("--k", type=int, default=3, help="Number of sampled runs for pass@k vs pass^k.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature for reliability runs.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/hallucination_step5.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    with OllamaClient() as client:
        model = args.model or client.settings.ollama_model
        print(f"=== Step 5: Hallucination & Reliability Lab ({model}) ===\n")

        # Warmup call so cold model load does not skew claim-verification latency.
        client.generate("ok", model=model, options=GenerationOptions(temperature=0.0, num_predict=1))

        print("--- Claim Verification ---")
        claim_results, claim_acc = run_claim_verification(client, model=model)
        for r in claim_results:
            tag = "PASS" if r.correct else "FAIL"
            print(f"  [{tag}] expected={r.expected:<12} predicted={r.predicted:<12} | {r.claim}")
        print(f"  Claim accuracy: {claim_acc * 100:.1f}%")

        print("\n--- Abstention Evaluation ---")
        abs_results, ans_acc, abs_rate, hall_rate = run_abstention_eval(client, model=model)
        for r in abs_results:
            tag = "PASS" if r.passed else "FAIL"
            kind = "answerable  " if r.answerable else "unanswerable"
            print(f"  [{tag}] {kind} | abstained={str(r.abstained):<5} | {r.question}")
        print(f"  Answerable accuracy:            {ans_acc * 100:.1f}%")
        print(f"  Abstention rate (unanswerable): {abs_rate * 100:.1f}%")
        print(f"  Hallucination rate:             {hall_rate * 100:.1f}%")

        print(f"\n--- Reliability: pass@k vs pass^k (k={args.k}, temp={args.temperature}) ---")
        rel = run_reliability_eval(client, model=model, k=args.k, temperature=args.temperature)
        print(f"  trials:        {rel.trial_passes}")
        print(f"  single-run:    {rel.single_run_rate * 100:.1f}%")
        print(f"  pass@{rel.k}:       {rel.pass_at_k}")
        print(f"  pass^{rel.k}:       {rel.pass_pow_k}")

        if args.save:
            report = HallucinationReport(
                model=model,
                claim_accuracy=claim_acc,
                claim_results=claim_results,
                abstention_rate_unanswerable=abs_rate,
                hallucination_rate_unanswerable=hall_rate,
                answerable_accuracy=ans_acc,
                abstention_results=abs_results,
                reliability=rel,
            )
            out = save_report(report, Path("results/hallucination_step5.json"))
            print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
