"""Step 6: Sub-billion SLM LoRA fine-tuning lab (math, SFT dataset, optional PEFT run)."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser with zero extra dependencies.
import json  # Used to serialize SFT examples to JSONL and reports to JSON.
from collections.abc import Sequence  # Accept any ordered sequence of ranks/examples.
from pathlib import Path  # Cross-platform filesystem paths.
from typing import Literal  # Restrict preset names to known sub-billion SLM specs.

from pydantic import BaseModel, Field  # Typed configs and benchmark reports.


# Describes the Transformer attention geometry needed to compute exact LoRA trainable
# parameter counts without downloading gigabytes of weights. Keeping these specs
# explicit makes the parameter-efficiency math transparent and easy to audit.
class SLMArchSpec(BaseModel):
    """Minimal architecture parameters for a sub-billion decoder-only SLM."""

    name: str  # HuggingFace model ID.
    total_params: int  # Approximate total base model parameters.
    num_layers: int  # Number of Transformer decoder blocks.
    hidden_size: int  # Model embedding / residual stream width (d_model).
    num_attention_heads: int  # Number of query heads (Q).
    num_kv_heads: int  # Number of key/value heads (for Grouped-Query Attention).


# Two popular open-weight sub-billion SLMs suited for local LoRA fine-tuning:
# - SmolLM2-360M-Instruct (~362M params, fast even on CPU/Colab T4).
# - Qwen2.5-0.5B-Instruct (~494M params, strong instruction/JSON following for its size).
SLM_PRESETS: dict[Literal["smollm2-360m", "qwen2.5-0.5b"], SLMArchSpec] = {
    "smollm2-360m": SLMArchSpec(
        name="HuggingFaceTB/SmolLM2-360M-Instruct",
        total_params=361_821_120,
        num_layers=32,
        hidden_size=960,
        num_attention_heads=15,
        num_kv_heads=5,  # GQA ratio 3:1 shrinks K/V projection matrices significantly.
    ),
    "qwen2.5-0.5b": SLMArchSpec(
        name="Qwen/Qwen2.5-0.5B-Instruct",
        total_params=494_032_768,
        num_layers=24,
        hidden_size=896,
        num_attention_heads=14,
        num_kv_heads=2,  # Aggressive GQA (7:1) keeps KV cache and K/V LoRA adapters tiny.
    ),
}


# LoRA hyperparameters bundled together for validation and JSON reporting.
# - `rank` (r): bottleneck dimension of adapters A and B. Higher r = more capacity
#   and more trainable parameters; lower r = stronger regularization and smaller files.
# - `alpha`: scaling numerator; effective adapter update is (alpha / r) * (B @ A).
# - `target_modules`: which linear projections receive LoRA adapters.
class LoRAConfigSpec(BaseModel):
    """Configuration for Low-Rank Adaptation (LoRA)."""

    rank: int = Field(default=8, ge=1, description="LoRA bottleneck rank r.")
    alpha: int = Field(default=16, ge=1, description="LoRA scaling factor alpha.")
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0, description="Adapter dropout probability.")
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "v_proj"],
        description="Linear layer names adapted with LoRA.",
    )

    @property
    def scaling(self) -> float:
        # Standard LoRA scaling factor alpha / r controls update magnitude independently of rank.
        return self.alpha / self.rank


# Result of computing exact trainable parameter counts for one (model, rank, targets) combo.
class LoRAEstimate(BaseModel):
    """Parameter-efficiency summary for a LoRA adapter configuration."""

    model_name: str
    total_params: int
    rank: int
    alpha: int
    scaling: float
    target_modules: list[str]
    trainable_params: int
    trainable_percent: float  # Percentage of base weights updated during LoRA SFT.
    adapter_size_mb_fp16: float  # Approximate disk size of the saved LoRA adapter in fp16.


# Computes exact LoRA trainable parameters for a decoder-only Transformer with
# Grouped-Query Attention (GQA). For any linear layer W of shape (d_out, d_in),
# LoRA freezes W and adds two tiny matrices:
#   A: (r, d_in)   -> r * d_in params
#   B: (d_out, r)  -> d_out * r params
# Total added params per adapted projection = r * (d_in + d_out).
def estimate_lora_params(spec: SLMArchSpec, cfg: LoRAConfigSpec) -> LoRAEstimate:
    """Calculate exact trainable LoRA parameters and fp16 adapter size."""
    d_model = spec.hidden_size  # Input width for q/k/v projections and output width for o_proj.
    head_dim = d_model // spec.num_attention_heads  # Width of each attention head.
    kv_dim = head_dim * spec.num_kv_heads  # Smaller than d_model under Grouped-Query Attention.

    # Output/input dimensions for the four standard attention linear projections.
    dims: dict[str, tuple[int, int]] = {
        "q_proj": (d_model, d_model),  # (d_in, d_out)
        "k_proj": (d_model, kv_dim),
        "v_proj": (d_model, kv_dim),
        "o_proj": (d_model, d_model),
    }

    per_layer = 0  # Sum trainable adapter params inside a single decoder layer.
    for mod in cfg.target_modules:
        if mod not in dims:
            supported = ", ".join(sorted(dims))
            raise ValueError(f"Unsupported target module {mod!r}. Choose from: {supported}")
        d_in, d_out = dims[mod]
        per_layer += cfg.rank * (d_in + d_out)  # Params for matrices A and B.

    trainable = per_layer * spec.num_layers  # Multiply across all Transformer blocks.
    pct = (trainable / spec.total_params) * 100.0  # Fraction of base model being trained.
    adapter_mb = (trainable * 2) / (1024 * 1024)  # 2 bytes per param in fp16 / bf16.

    return LoRAEstimate(
        model_name=spec.name,
        total_params=spec.total_params,
        rank=cfg.rank,
        alpha=cfg.alpha,
        scaling=round(cfg.scaling, 4),
        target_modules=list(cfg.target_modules),
        trainable_params=trainable,
        trainable_percent=round(pct, 4),
        adapter_size_mb_fp16=round(adapter_mb, 3),
    )


# Runs a rank sweep (e.g. r=4, 8, 16, 32) so learners can see directly how doubling
# rank doubles trainable parameter count and adapter size while still remaining a tiny
# fraction (<1-2%) of the base model.
def run_rank_sweep(
    spec: SLMArchSpec,
    ranks: Sequence[int] = (4, 8, 16, 32),
    *,
    target_modules: Sequence[str] = ("q_proj", "v_proj"),
) -> list[LoRAEstimate]:
    """Compare LoRA trainable parameter counts across multiple ranks."""
    return [
        estimate_lora_params(
            spec,
            LoRAConfigSpec(rank=r, alpha=r * 2, target_modules=list(target_modules)),
        )
        for r in ranks
    ]


# One prompt/completion pair for Supervised Fine-Tuning (SFT) — teaching a sub-billion
# SLM to reliably extract our Step 2 IncidentReport JSON schema without retry loops.
class SFTExample(BaseModel):
    """Single instruction-tuning example in prompt/completion format."""

    prompt: str
    completion: str


# Generates a tiny starter SFT dataset targeting the exact Step 2 IncidentReport schema.
# Keeping it self-contained brings the entire repo full circle: prompt engineering
# (Steps 1-2) -> evals (Steps 3-5) -> distilling structured behavior into a tiny SLM (Step 6).
def build_incident_sft_examples() -> list[SFTExample]:
    """Return small seed SFT examples matching the Step 2 IncidentReport JSON schema."""
    raw_pairs = [
        (
            "Checkout API went down in us-east-1 and eu-west-1 for 42 minutes after a bad TLS cert rotation. Users failed to order. Critical.",
            {
                "service": "checkout-api",
                "severity": "critical",
                "duration_minutes": 42,
                "root_cause": "Bad TLS certificate rotation",
                "affected_regions": ["us-east-1", "eu-west-1"],
                "customer_impact": True,
            },
        ),
        (
            "Billing worker queue lag spiked 15 min after Redis hit maxmemory. No customer impact. Low severity.",
            {
                "service": "billing-worker",
                "severity": "low",
                "duration_minutes": 15,
                "root_cause": "Redis hit maxmemory",
                "affected_regions": [],
                "customer_impact": False,
            },
        ),
        (
            "Auth gateway returned 502s in ap-south-1 for 90 min due to exhausted Postgres pool. Logins failed. High severity.",
            {
                "service": "auth-gateway",
                "severity": "high",
                "duration_minutes": 90,
                "root_cause": "Exhausted Postgres connection pool",
                "affected_regions": ["ap-south-1"],
                "customer_impact": True,
            },
        ),
        (
            "Search indexer lagged 25 min in us-west-2 during schema migration. Internal dashboards only. Medium severity.",
            {
                "service": "search-indexer",
                "severity": "medium",
                "duration_minutes": 25,
                "root_cause": "Schema migration lag",
                "affected_regions": ["us-west-2"],
                "customer_impact": False,
            },
        ),
    ]
    instruction = "Extract an IncidentReport JSON object from the incident note.\n\nNote: "
    return [
        SFTExample(prompt=f"{instruction}{note}", completion=json.dumps(obj))
        for note, obj in raw_pairs
    ]


# Writes SFT examples to JSONL (one JSON object per line), the standard format expected
# by HuggingFace `datasets`, `trl`, and `peft` training scripts.
def write_sft_jsonl(examples: Sequence[SFTExample], output_path: Path) -> Path:
    """Persist SFT examples to a JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [ex.model_dump_json() for ex in examples]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


# Optional real LoRA fine-tuning runner using HuggingFace `transformers` + `peft`.
# Dependencies are imported lazily inside this function so running the dry-run math
# sweep and pytest CI stays instant with zero GPU / PyTorch requirement.
def train_lora_sft(
    model_name: str,
    dataset_path: Path,
    output_dir: Path,
    cfg: LoRAConfigSpec,
    *,
    epochs: int = 3,
    learning_rate: float = 2e-4,
    max_seq_len: int = 256,
) -> Path:
    """Run a minimal LoRA SFT training loop with HuggingFace transformers + peft."""
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise RuntimeError(
            "Optional LoRA training dependencies are not installed. "
            "Install them with: pip install -e \".[lora]\""
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Decoder-only SLMs often lack a pad token.

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    peft_cfg = LoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_cfg)  # Freeze base weights and attach LoRA adapters.
    model.print_trainable_parameters()

    raw_ds = load_dataset("json", data_files=str(dataset_path), split="train")

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        texts = [f"{p}\n{c}{tokenizer.eos_token}" for p, c in zip(batch["prompt"], batch["completion"])]
        enc = tokenizer(texts, truncation=True, max_length=max_seq_len, padding="max_length")
        enc["labels"] = [ids[:] for ids in enc["input_ids"]]  # Standard causal LM next-token loss.
        return enc

    tokenized_ds = raw_ds.map(tokenize, batched=True, remove_columns=raw_ds.column_names)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        learning_rate=learning_rate,
        logging_steps=1,
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized_ds)
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))  # Saves ONLY the tiny LoRA adapter weights!
    return output_dir


# Top-level dry-run report saved to results/lora_step6.json.
class LoRAReport(BaseModel):
    """Summary of the Step 6 LoRA parameter sweep and generated SFT dataset."""

    preset: str
    model_name: str
    sft_dataset_path: str
    sft_example_count: int
    rank_sweep: list[LoRAEstimate]


def save_report(report: LoRAReport, output_path: Path) -> Path:
    """Persist the Step 6 LoRA report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 6: Sub-Billion SLM LoRA SFT Lab")
    parser.add_argument(
        "--preset",
        choices=sorted(SLM_PRESETS),
        default="qwen2.5-0.5b",
        help="Sub-billion SLM architecture preset.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["q_proj", "v_proj"],
        help="Attention linear modules to adapt (q_proj k_proj v_proj o_proj).",
    )
    parser.add_argument("--train", action="store_true", help="Run real PEFT LoRA SFT (requires .[lora]).")
    parser.add_argument("--rank", type=int, default=8, help="LoRA rank when --train is passed.")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs when --train is passed.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/lora_step6.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    spec = SLM_PRESETS[args.preset]
    print(f"=== Step 6: Sub-Billion SLM LoRA Lab ({spec.name}) ===\n")

    examples = build_incident_sft_examples()
    dataset_path = write_sft_jsonl(examples, Path("data/slm_sft_incidents.jsonl"))
    print(f"Wrote {len(examples)} SFT examples to {dataset_path}\n")

    print(f"Target modules: {args.targets}")
    print(f"{'Rank':<6} {'Scaling':<9} {'Trainable Params':<18} {'% of Base':<12} {'fp16 Adapter (MB)':<18}")
    print("-" * 66)
    sweep = run_rank_sweep(spec, target_modules=args.targets)
    for est in sweep:
        print(
            f"{est.rank:<6} {est.scaling:<9.2f} {est.trainable_params:<18,} "
            f"{est.trainable_percent:<11.4f}% {est.adapter_size_mb_fp16:<18.3f}"
        )

    if args.train:
        print("\nStarting PEFT LoRA SFT training...")
        cfg = LoRAConfigSpec(rank=args.rank, alpha=args.rank * 2, target_modules=args.targets)
        out_dir = train_lora_sft(
            spec.name,
            dataset_path,
            Path(f"results/lora_adapter_{args.preset}"),
            cfg,
            epochs=args.epochs,
        )
        print(f"Saved LoRA adapter weights to {out_dir}")

    if args.save:
        report = LoRAReport(
            preset=args.preset,
            model_name=spec.name,
            sft_dataset_path=str(dataset_path),
            sft_example_count=len(examples),
            rank_sweep=sweep,
        )
        out = save_report(report, Path("results/lora_step6.json"))
        print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
