"""Unit tests for Step 6 (slm_lora_lab) — math, dataset builder, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from token_lens.slm_lora_lab import (
    SLM_PRESETS,
    LoRAConfigSpec,
    build_incident_sft_examples,
    estimate_lora_params,
    run_rank_sweep,
    write_sft_jsonl,
)


def test_estimate_lora_params_qwen_gqa_math() -> None:
    spec = SLM_PRESETS["qwen2.5-0.5b"]
    cfg = LoRAConfigSpec(rank=8, alpha=16, target_modules=["q_proj", "v_proj"])
    est = estimate_lora_params(spec, cfg)

    # q_proj: 8 * (896 + 896) = 14336; head_dim = 896 // 14 = 64; kv_dim = 64 * 2 = 128
    # v_proj: 8 * (896 + 128) = 8192; per layer = 22528; across 24 layers = 540,672
    assert est.trainable_params == 540_672
    assert est.scaling == 2.0
    assert est.trainable_percent < 0.2


def test_estimate_lora_params_rejects_unknown_module() -> None:
    spec = SLM_PRESETS["smollm2-360m"]
    cfg = LoRAConfigSpec(rank=4, alpha=8, target_modules=["bad_proj"])
    with pytest.raises(ValueError, match="Unsupported target module"):
        estimate_lora_params(spec, cfg)


def test_run_rank_sweep_scales_linearly_with_rank() -> None:
    spec = SLM_PRESETS["smollm2-360m"]
    sweep = run_rank_sweep(spec, ranks=(4, 8, 16))
    assert [e.rank for e in sweep] == [4, 8, 16]
    assert sweep[1].trainable_params == sweep[0].trainable_params * 2
    assert sweep[2].trainable_params == sweep[1].trainable_params * 2


def test_build_and_write_sft_jsonl(tmp_path: Path) -> None:
    examples = build_incident_sft_examples()
    assert len(examples) >= 4
    # Every completion must be valid JSON containing required IncidentReport keys.
    first_obj = json.loads(examples[0].completion)
    assert {"service", "severity", "duration_minutes", "root_cause", "customer_impact"} <= first_obj.keys()

    out_path = write_sft_jsonl(examples, tmp_path / "sft.jsonl")
    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(examples)
