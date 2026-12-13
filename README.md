# pretrain-eval

A git-native evaluation suite and local Python webserver for tracking **model pretraining trajectories** and benchmarking **pretrained base models**.

## Highlights

- **Git-native source of truth:** Evaluation stats live directly in `results/` as canonical `.json` (default), `.yaml`, or `.toml` files—one file per eval run for clean diffs and zero merge conflicts.
- **Pretraining-first metrics & graphs:**
  - Tokenizer-agnostic **Bits-Per-Byte (BPB)** across validation domains (`web`, `code`, `math`, `prose`) with position-bucketed NLL (`0–512`, `512–2k`, `2k–8k`) to spot context/RoPE issues.
  - Plot trajectories over **Step**, **Tokens Seen**, **FLOPs (`6ND`)**, or **Date**, with **already-pretrained base models overlaid as horizontal reference baselines**.
  - Composite averages, log scales, EMA smoothing, `±1 stderr` error bands, Pareto scaling scatter plots, and A/B metric diffs with significance z-scores.
- **Unified backends & runner adapters:**
  - **Local HuggingFace** checkpoints & Hub base models (`hf_local`)
  - **Local inference servers** (vLLM, SGLang, `llama.cpp`) & **Remote APIs** (Together, Fireworks, OpenRouter, OpenAI) via unified `openai_compat` with preflight prompt-logprob capability probing
  - **Pluggable Custom Checkpoints** (`custom_ckpt` via `CustomModelAdapter` loader hook)
  - Wraps **EleutherAI `lm-evaluation-harness`** alongside the built-in **native BPB runner**
- **Process-isolated job queue:** Evals launched from the web UI run in isolated subprocesses with GPU pinning (`CUDA_VISIBLE_DEVICES`), live SSE progress/log streaming, and clean cancellation/VRAM release.

## Quickstart

```bash
# 1. Install core webserver, CLI, native BPB runner, and API client
uv sync

# Optional extras for local PyTorch/HF models and lm-evaluation-harness:
uv sync --extra hf --extra lm-eval

# 2. Preview the interactive dashboard with bundled demo trajectories & baselines
uv run pretrain-eval serve --demo --open

# 3. Serve your real repository results/ directory
uv run pretrain-eval serve
```

## CLI Commands

```bash
# Run an evaluation from CLI (writes canonical JSON to results/)
uv run pretrain-eval run \
  --backend hf_local --model Qwen/Qwen2.5-0.5B \
  --suite bpb_domains --name Qwen2.5-0.5B

# Evaluate against a local vLLM / SGLang / llama.cpp server or remote API
uv run pretrain-eval probe --backend openai_compat --base-url http://127.0.0.1:8001/v1 --model my-base-model
uv run pretrain-eval run \
  --backend openai_compat --base-url http://127.0.0.1:8001/v1 \
  --model my-base-model --suite pretrain_fast --name my-base-model

# Sweep a directory of pretraining checkpoints (skips already-evaluated steps)
uv run pretrain-eval sweep /path/to/checkpoints/exp01 \
  --run-id exp01 --suite pretrain_fast --tokens-per-step 2000000 --num-params 1000000000

# Import existing EleutherAI lm-evaluation-harness JSON output into results/
uv run pretrain-eval import-lm-eval path/to/lm_eval_results.json --name Llama-3.2-1B --num-params 1235814400

# Validate all JSON/YAML/TOML files in results/ and configs/ (great for CI)
uv run pretrain-eval validate
```

## Repository Layout

- `configs/suites/` — Declarative benchmark suites (`bpb_domains`, `pretrain_fast`, `base_core`, `base_generative`)
- `configs/backends/presets.yaml` — Connection templates for local servers & remote APIs (secrets are always resolved from env vars, never stored in git)
- `configs/datasets/sample_val.jsonl` — Built-in multi-domain validation shard for out-of-the-box BPB evals
- `results/` — Git-tracked evaluation stats (`baselines/` and `runs/`)
- `examples/demo_results/` — Sample JSON/YAML/TOML trajectories & pretrained baselines for `--demo`
- `.eval_cache/` — Gitignored local job logs and per-sample `.jsonl.gz` diagnostics
