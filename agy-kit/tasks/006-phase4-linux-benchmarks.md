# 006 · Phase 4: Real Hardware Benchmarks on Linux PC (RTX 5070 12 GB + 32 GB RAM)

**Owner:** oo-builder
**From:** lead · **Date:** 2026-12-23 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Run real, reproducible **OffloadOptimiser** benchmarks on this Linux PC (AMD Ryzen 7 7800X3D, RTX 5070 12 GB VRAM, 32 GB RAM) across the full ungated PC model suite—covering both `llama.cpp` (`llama-completion` build 13368) and `PyTorch / HuggingFace` (`accelerate`, `bitsandbytes`, optional `AirLLM`)—and save all raw JSONL logs, hardware profile, model manifest, reproducible runner script, and Pareto analysis under `working/benchmarks/`.

### User's verbatim Phase 4 decisions (2026-12-23)
- Model set: `"(Recommended) Full PC suite (~60 GB): Qwen3-8B (HF BF16 + GGUF), Qwen3-14B, Qwen3-32B, Qwen3-30B-A3B MoE"`
- VRAM headroom: `"Start immediately with current ~6.4 GiB free VRAM (realistic desktop load)"`
- Device order: `"Linux PC only for now — do MacBook & iPhone 15 after PC results are in"`

## Inputs
- `agy-kit/PLAN.md` (Phase 4 scope & checker standards)
- `working/research/benchmark-plan-v1.md` (model suite, required metrics, JSONL schema, 4-stage pruned search)
- `working/research/offload-taxonomy-v1.md` (offload flags & caveats)
- `working/code/` (PASS-verified OffloadOptimiser CLI & backends)

## Rules / limits
- Only create/edit files inside `working/benchmarks/` and `working/code/` (plus `agy-kit/STATUS.md`, `agy-kit/QUESTIONS.md`, and `agy-kit/tasks/006-phase4-linux-benchmarks.result.md`).
- **Keep weights & venv gitignored:** Store downloaded models in `working/benchmarks/models/` and the PyTorch Python venv in `working/benchmarks/.venv/` (both are already in `.gitignore`). Never commit multi-GB weights.
- **Zero invented or extrapolated numbers:** Every single number in JSONL logs, summaries, and `.result.md` must come from actual execution on this RTX 5070 PC. Keep failed/OOM trials in the raw JSONL too—they are valuable proof of where each strategy hits memory ceilings!
- **Document desktop VRAM load honestly:** Record the exact free VRAM at start (`offload-opt profile --json > working/benchmarks/hardware-linux-rtx5070.json`) and note in metadata/summaries that these runs were executed under realistic desktop VRAM load (~6.4 GiB free of 12.2 GiB total).
- **Environment setup:** `/usr/sbin/uv` is installed on this PC. Create `working/benchmarks/.venv` with Python 3.12 via `uv venv --python 3.12 working/benchmarks/.venv` and install CUDA-enabled `torch`, `transformers`, `accelerate`, `bitsandbytes`, `huggingface_hub`, `psutil` (and `airllm` only if it installs cleanly without breaking `torch`/`transformers`; if incompatible, document clearly). Leave system Python 3.14 untouched.
- **Model downloads (all ungated Apache-2.0):**
  1. `Qwen3-8B` (`Q4_K_M` GGUF) — fits in free VRAM; fast dense baseline
  2. `Qwen/Qwen3-8B` (HuggingFace `BF16`, ~16 GB) — exceeds 12 GB VRAM; showcases `PyTorch/HF` (`bnb_4bit`, `bnb_8bit`, `accelerate_gpu_cpu`, `accelerate_disk` if included)
  3. `Qwen3-14B` (`Q4_K_M` GGUF, ~9 GB) — exceeds ~6.4 GiB free VRAM; dense partial offload + KV-quant showcase
  4. `Qwen3-32B` (`Q4_K_M` GGUF, ~18.4 GB) — exceeds entire 12 GB VRAM; heavy dense `-ngl` / `-ncffn` / `-lm` offload showcase
  5. `Qwen3-30B-A3B` (`Q4_K_M` GGUF, ~18 GB) — **flagship MoE offload showcase** (`-ngl`, `-cmoe`, `-ncmoe`, `--moe-cache-mib`, `-ot \.ffn_.*exps=CPU`)
  - Record exact HF repo ID, filename, direct download URL, byte size, and SHA-256 (for every GGUF file, plus repo commit SHA for HF `Qwen/Qwen3-8B`) in `working/benchmarks/models-manifest.json`.
- **Live bug fixes allowed:** If real GPU execution exposes any bug in `working/code/` (e.g., `llama-completion` output format on build 13368, `pytorch_worker.py` with installed `transformers`/`accelerate`/`bitsandbytes`, or VRAM/RSS capture), fix it cleanly in `working/code/`, add a regression unit test, re-run the full unit test suite, and list every code change in `.result.md`.
- **Keep runtime reasonable:** Use the built-in 4-stage pruned optimizer (`offload-opt optimize`). For `Qwen/Qwen3-8B` PyTorch/HF runs, keep `--timeout 300` (and skip ultra-slow multi-hour disk-streaming trials unless they complete within timeout; record `timeout` honestly if hit).

## Done when
- [ ] `working/benchmarks/hardware-linux-rtx5070.json` captured live via `offload-opt profile --json`.
- [ ] `working/benchmarks/.venv` created via `uv` (Python 3.12 + CUDA `torch`, `transformers`, `accelerate`, `bitsandbytes`, `huggingface_hub`, `psutil`) and verified with `torch.cuda.is_available() == True` on RTX 5070.
- [ ] All 5 models downloaded to `working/benchmarks/models/` and cataloged with exact repo ID, filename, URL, byte size, and SHA-256 / commit hash in `working/benchmarks/models-manifest.json`.
- [ ] Real `offload-opt optimize` runs completed for all 5 models, with crash-safe raw JSONL saved in `working/benchmarks/raw/`:
  - `linux-rtx5070-qwen3-8b-gguf.jsonl`
  - `linux-rtx5070-qwen3-8b-hf.jsonl`
  - `linux-rtx5070-qwen3-14b-gguf.jsonl`
  - `linux-rtx5070-qwen3-32b-gguf.jsonl`
  - `linux-rtx5070-qwen3-30b-a3b-gguf.jsonl`
- [ ] Combined & per-model Pareto analysis generated via `offload-opt analyze` into `working/benchmarks/summary-linux-rtx5070.md` and `working/benchmarks/summary-linux-rtx5070.json`.
- [ ] Reproducible shell script saved at `working/benchmarks/run-linux-rtx5070.sh`.
- [ ] If any `working/code/` edits were needed during live runs, full unit test suite re-run and passing with 0 failures.
- [ ] Result written to `agy-kit/tasks/006-phase4-linux-benchmarks.result.md` (with key real numbers pasted straight from JSONL/analyze, exact commands, and any caveats/OOMs), `done:` line added to `agy-kit/STATUS.md`, and lead pinged.
