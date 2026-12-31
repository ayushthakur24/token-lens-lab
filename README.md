# token-lens-lab

Hands-on lab for LLM internals: sampling/logprobs, Pydantic v2 structured outputs, context-window benchmarks, raw no-framework agent loop, hallucination evals, and sub-billion SLM LoRA fine-tuning.

Configured to run **locally with Ollama** (default: `llama3.2:3b`) via raw `httpx` — no heavy agent frameworks.

## Roadmap

- [x] **Step 1 (`sampling_lab.py`)** — Next-token prediction, temperature / top-p / top-k sweeps, logprobs, entropy & perplexity
- [x] **Step 2 (`structured_outputs.py`)** — Raw JSON vs Pydantic retry vs native schema
- [x] **Step 3 (`context_lab.py`)** — Lost-in-the-middle & prefix/KV cache latency test
- [x] **Step 4 (`agent_loop.py`)** — Raw ReAct + tool-calling loop (no framework)
- [x] **Step 5 (`hallucination_eval.py`)** — Claim verification, abstention & pass^k
- [x] **Step 6 (`slm_lora_lab.py`)** — Sub-billion SLM (e.g. Qwen2.5-0.5B / SmolLM2) LoRA SFT

## Quickstart (Local Ollama)

1. Ensure Ollama is running and you have a small model pulled (already available: `llama3.2:3b`):
   ```powershell
   ollama list
   # Optional smaller models for faster sweeps:
   # ollama pull qwen2.5:0.5b
   ```

2. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

3. Copy `.env.example` to `.env` if you want to override defaults:
   ```powershell
   Copy-Item .env.example .env
   ```

4. Run unit tests (mocked HTTP, fast):
   ```powershell
   pytest
   ```

5. Run **Step 1 (Sampling & Logprobs Lab)** against your local Ollama model:
   ```powershell
   python -m token_lens.sampling_lab --save
   ```
   Try a custom prompt or model:
   ```powershell
   python -m token_lens.sampling_lab --model llama3.2:3b --prompt "The capital of Japan is" --top-logprobs 8
   ```

6. Run **Step 2 (Structured Outputs Lab)** to compare raw JSON vs Pydantic retry vs native JSON Schema:
   ```powershell
   python -m token_lens.structured_outputs --save
   ```

7. Run **Step 3 (Context Window & KV Cache Lab)** to test lost-in-the-middle recall and prefix caching:
   ```powershell
   python -m token_lens.context_lab --save
   ```

8. Run **Step 4 (Raw ReAct Agent Loop)** to watch a zero-framework tool-calling agent solve a multi-step task:
   ```powershell
   python -m token_lens.agent_loop --save
   ```

9. Run **Step 5 (Hallucination & Reliability Lab)** for claim verification, abstention, and `pass@k` vs `pass^k`:
   ```powershell
   python -m token_lens.hallucination_eval --save
   ```

10. Run **Step 6 (Sub-Billion SLM LoRA Lab)** to compute exact LoRA parameter counts and generate the SFT dataset (`data/slm_sft_incidents.jsonl`):
   ```powershell
   python -m token_lens.slm_lora_lab --save
   # Optional real PEFT training (needs GPU/CPU + .[lora]):
   # pip install -e ".[lora]"
   # python -m token_lens.slm_lora_lab --train --preset qwen2.5-0.5b --rank 8 --epochs 3
   ```
