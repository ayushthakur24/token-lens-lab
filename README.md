# token-lens-lab

Hands-on lab for LLM internals: sampling/logprobs, Pydantic v2 structured outputs, context-window benchmarks, raw no-framework agent loop, hallucination evals, and sub-billion SLM LoRA fine-tuning.

Configured to run **locally with Ollama** (default: `llama3.2:3b`) via raw `httpx` — no heavy agent frameworks. All 6 labs include paragraph-style + inline comments explaining *why* every design choice exists, plus mocked HTTP unit tests (`29 passed`).

## Roadmap

- [x] **Step 1 (`sampling_lab.py`)** — Next-token prediction, temperature / top-p / top-k sweeps, logprobs, entropy & perplexity
- [x] **Step 2 (`structured_outputs.py`)** — Raw JSON vs Pydantic retry vs native schema
- [x] **Step 3 (`context_lab.py`)** — Lost-in-the-middle & prefix/KV cache latency test
- [x] **Step 4 (`agent_loop.py`)** — Raw ReAct + tool-calling loop (no framework)
- [x] **Step 5 (`hallucination_eval.py`)** — Claim verification, abstention & `pass@k` vs `pass^k`
- [x] **Step 6 (`slm_lora_lab.py`)** — Sub-billion SLM (Qwen2.5-0.5B / SmolLM2-360M) LoRA math, SFT dataset & optional PEFT runner

## Benchmark Summary (Measured Locally on `llama3.2:3b`)

| Lab | Experiment | Key Measured Result | Core Engineering Takeaway |
| :--- | :--- | :--- | :--- |
| **Step 1** | Next-token distribution (`"The capital of France is"`) | `'Paris'` `p=0.9314`, top-8 mass `0.9959`, entropy `0.2937 nats` | High certainty collapses probability onto a few tokens. |
| **Step 1** | Sampling sweep (32 tokens, `seed=42`) | `greedy` ppl `1.4419` → `low_temp` `1.4035` → `balanced` `1.9586` → `creative` `2.8178` | Higher temperature flattens logits, nearly doubling perplexity and lexical diversity. |
| **Step 2** | Structured outputs (`IncidentReport`, 3 cases) | All 3 strategies `3/3 (100%)`; steady-state avg: `pydantic_retry` `1064.5 ms` vs `native_schema` `1090.7 ms` (cold call #1: `12391.8 ms`) | Grammar-constrained decoding adds ~2% overhead for guaranteed schema validity. Always warm up before timing! |
| **Step 3** | Lost-in-the-middle (12 memos, 292 tokens) | `100%` hit rate (`pos=0.00` `316.3 ms` → `pos=1.00` `174.1 ms`) | Even short retrieval sweeps show prefix KV-cache reuse as later positions skip earlier memos. |
| **Step 3** | KV / prefix cache (`~549` tokens) | `cold` `3.6%` cached (`794.1 ms`) → `warm` **`98.0%`** cached (`543.7 ms`, **`1.46×` speedup**) → `invalidated` `3.6%` (`655.0 ms`) | Put static instructions first and dynamic data last — editing token 0 wipes the entire prefix cache. |
| **Step 4** | Raw ReAct agent loop (`checkout-api` SLO) | Coerced string args `"99.95"` / `"30"` → computed `21.6` min at step 2; hit `max_steps=6` (`10939.9 ms`) | Small agents need (1) boundary type coercion, (2) duplicate tool-call detection, and (3) hard `max_steps` caps. |
| **Step 5** | Claim verification & abstention (`k=3, temp=0.7`) | Claim acc `33.3%`; abstention `100.0%` / hallucination `0.0%` / **answerable acc `0.0%`**; `pass@3=True`, `pass^3=True` | Never celebrate `0%` hallucination rate without checking utility — over-refusal games abstention metrics. |
| **Step 6** | LoRA rank sweep (`Qwen2.5-0.5B-Instruct`, `q_proj`+`v_proj`, `α=2r`) | `r=4`: `270K` (`0.055%`, `0.52 MB`) → `r=8`: `541K` (`0.109%`, `1.03 MB`) → `r=16`: `1.08M` (`0.219%`, `2.06 MB`) → `r=32`: `2.16M` (`0.438%`, `4.13 MB`) | Doubling `r` doubles adapter size linearly; keeping `α=2r` locks scaling at `2.00` while training `<0.5%` of base weights. |

Raw JSON outputs live in [`results/`](results/).

## Quickstart (Local Ollama)

1. Ensure Ollama is running with a small model pulled (e.g., `llama3.2:3b`):
   ```powershell
   ollama list
   # Optional smaller model:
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

4. Run the full mocked test suite (fast CI, no live Ollama required):
   ```powershell
   pytest -v
   ```

5. Run any of the 6 labs directly:
   ```powershell
   python -m token_lens.sampling_lab --save
   python -m token_lens.structured_outputs --save
   python -m token_lens.context_lab --save
   python -m token_lens.agent_loop --save
   python -m token_lens.hallucination_eval --save
   python -m token_lens.slm_lora_lab --save
   ```
   *(Optional real PEFT LoRA training for Step 6: `pip install -e ".[lora]"` then `python -m token_lens.slm_lora_lab --train --preset qwen2.5-0.5b --rank 8 --epochs 3`.)*

## Repo Layout

```text
token-lens-lab/
├── pyproject.toml
├── .env.example
├── README.md
├── src/token_lens/
│   ├── config.py                  # Pydantic v2 settings loader
│   ├── client.py                  # Minimal httpx Ollama client (logprobs, format, KV cache counts)
│   ├── sampling_lab.py            # Step 1: temp/top-p/top-k + logprobs/entropy/perplexity
│   ├── structured_outputs.py      # Step 2: raw JSON vs Pydantic retry vs native JSON Schema
│   ├── context_lab.py             # Step 3: lost-in-the-middle + KV/prefix cache benchmark
│   ├── agent_loop.py              # Step 4: raw ReAct + tool-calling loop (no framework)
│   ├── hallucination_eval.py      # Step 5: claim verification, abstention & pass@k vs pass^k
│   └── slm_lora_lab.py            # Step 6: sub-billion SLM LoRA math, SFT dataset & PEFT runner
├── data/                          # Generated SFT seed JSONL
├── tests/                         # 29 mocked pytest unit tests
└── results/                       # Saved JSON benchmark reports (steps 1–6)
```
