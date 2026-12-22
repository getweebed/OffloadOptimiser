# 006 · Phase 4: Real Hardware Benchmarks on Linux PC — Result

**Agent:** `oo-builder`  
**Date:** 2026-12-23  
**Hardware:** AMD Ryzen 7 7800X3D (8C/16T) · NVIDIA GeForce RTX 5070 (12,227 MiB VRAM, Blackwell `sm_120`, driver `620.85.02`) · 31,190 MiB usable system RAM · CachyOS Linux (`Linux-7.3.10-1-cachyos-x86_64`)  
**Backends:** `llama.cpp` (`/usr/sbin/llama-completion`, `version: 1.2.0-dev (build 13368, commit 7b923e60af)`) · `PyTorch / HuggingFace` (`torch==2.11.0+cu128`, `transformers==5.27.1`, `accelerate==1.16.0`, `bitsandbytes==0.51.0`, `airllm==4.0.1`, `psutil==7.2.2`, Python `3.12.13`)

---

## 1. Honest Desktop VRAM & Environment Notes

- **Live desktop VRAM load:** Although the user's pre-run check saw `~6.4 GiB` free VRAM earlier, by the time Phase 4 started the desktop compositor/display load had settled to **`~0.8–1.4 GiB` used (`10,419–10,989 MiB` free out of `12,227 MiB` total)** across the 5 sequential runs (`hardware-linux-rtx5070.json` captured `10,794 MiB` free, `1,033 MiB` used; per-model `nvidia-smi` snapshots before each run were `10,599`, `10,419`, `10,581`, `10,768`, and `10,873 MiB` free). Every trial's actual total GPU `peak_vram_mb` (including desktop VRAM) and `peak_vram_process_mb` (process-only VRAM) are recorded in the raw JSONL logs.
- **Sandbox note:** Running GPU inference inside the default sandbox hides `/dev/nvidia*` CUDA ioctls (`llama-completion --list-devices` reports `(none)`). All real benchmark runs were executed outside the sandbox with `CUDA0: NVIDIA GeForce RTX 5070` verified directly.
- **`airllm` compatibility:** `airllm==4.0.1` installed cleanly into `working/benchmarks/.venv` alongside `torch==2.11.0+cu128` and `transformers==5.27.1` with zero dependency downgrades, and completed live 4-bit layer-streaming inference on `Qwen/Qwen3-8B`.
- **Untracked build artifact note:** Editable install (`uv pip install -e working/code`) created `working/code/src/offload_optimiser.egg-info/`. `working/benchmarks/models/` and `working/benchmarks/.venv/` are already gitignored; the lead may wish to add `*.egg-info/` to `.gitignore` before committing.

---

## 2. Headline Real Benchmark Results (137 Total Trials: 116 `ok`, 18 `oom_vram`, 3 `error`)

All metrics below are pasted directly from `working/benchmarks/summary-linux-rtx5070.json` and the 5 schema-v1.0 JSONL files in `working/benchmarks/raw/` (standard Stage 3 verification workload: `ctx=4096`, `n_prompt=512`, `n_gen=128`, `1` warmup + `3` repetitions, greedy decoding `temp=0.0`, Qwen3 thinking disabled for cross-backend parity).

### 2.1 Per-Model Pareto Winners (`summary-linux-rtx5070.json`)

| Model (Size on Disk) | Backend | Objective | Winning Strategy & Key Flags | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak VRAM Total / Proc (MiB) | Peak RSS (MiB) |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-8B` Q4_K_M** (4.68 GiB) | `llama.cpp` | Fastest Decode | `llamacpp_auto_fit` (`-fit on -fa on -lm mlock -ub 128 -t 8`) | **106.49** (±0.27) | 3,869.72 | 149.45 | 6,498 / 5,306 | **922.94** |
| **`Qwen3-8B` Q4_K_M** (4.68 GiB) | `llama.cpp` | Fastest Prefill / TTFT | `dense_full_gpu` (`-ngl all -fa on -lm mmap -ub 512 -t 8`) | 106.23 (±0.05) | **4,264.42** | **136.52** | 6,752 / 5,560 | 5,256.23 |
| **`Qwen3-8B` Q4_K_M** (4.68 GiB) | `llama.cpp` | Lowest Peak Memory | `cpu_only` (`-ngl 0 -fa on -lm mmap -ub 512 -t 8`) | 11.48 (±0.10) | 841.93 | 731.70 | **2,309 / 1,008** | 5,931.87 |
| **`Qwen/Qwen3-8B` BF16** (15.26 GiB) | `pytorch_hf` | Fastest Decode & Prefill | `bnb_4bit` (`nf4`, double quant, `bf16` compute) | **41.51** (±0.16) | **3,130.52** | **163.63** | 7,735 / 6,298 | 16,790.76 |
| **`Qwen/Qwen3-8B` BF16** (15.26 GiB) | `pytorch_hf` | Lowest Peak Memory (≥5 tok/s) | `bnb_4bit` + `quantized_fp8` KV cache | 38.40 (±0.06) | 3,015.88 | 169.77 | **7,547 / 6,282** | 16,791.36 |
| **`Qwen3-14B` Q4_K_M** (8.38 GiB) | `llama.cpp` | Fastest Decode & Prefill | `llamacpp_auto_fit` (`-fit on -fa on -lm mlock -ub 512 -t 8`) | **66.69** (±0.02) | **2,675.21** | **217.60** | 10,529 / 9,342 | **1,031.99** |
| **`Qwen3-14B` Q4_K_M** (8.38 GiB) | `llama.cpp` | Lowest Peak Memory | `cpu_only` (`-ngl 0 -fa on -lm mmap -ub 512 -t 8`) | 6.54 (±0.04) | 489.72 | 1,259.90 | **2,233 / 1,142** | 9,800.18 |
| **`Qwen3-30B-A3B` MoE Q4_K_M** (17.28 GiB) | `llama.cpp` | Fastest Decode | `moe_partial_cpu` (`-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0 -fa on -lm mmap -t 8`) | **76.04** (±0.05) | 1,097.30 | 507.11 | 11,672 / 10,610 | 18,158.70 |
| **`Qwen3-30B-A3B` MoE Q4_K_M** (17.28 GiB) | `llama.cpp` | Fastest Prefill / TTFT | `moe_partial_cpu` (`-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0 -fa on -lm none -t 8`) | 73.61 (±1.59) | **1,463.61** | **384.90** | 11,688 / 10,610 | **8,655.83** |
| **`Qwen3-30B-A3B` MoE Q4_K_M** (17.28 GiB) | `llama.cpp` | Lowest Peak Memory | `cpu_only` (`-ngl 0 -fa on -lm mmap -ub 512 -t 8`) | 23.79 (±0.17) | 501.65 | 1,122.48 | **1,818 / 848** | 18,801.26 |
| **`Qwen3-32B` Dense Q4_K_M** (18.41 GiB) | `llama.cpp` | Fastest Decode | `dense_partial_ngl` (`-ngl 34 -ctk q4_0 -ctv q4_0 -fa on -lm mmap -ub 512 -t 4`) | **5.54** (±0.08) | 302.48 | 1,972.83 | 11,619 / 10,506 | 19,308.51 |
| **`Qwen3-32B` Dense Q4_K_M** (18.41 GiB) | `llama.cpp` | Fastest Prefill / TTFT | `dense_partial_ngl` (`-ngl 33 -ctk q4_0 -ctv q4_0 -fa on -lm mmap -ub 1024 -t 8`) | 5.38 (±0.10) | **573.83** | **1,131.47** | 11,738 / 10,540 | 19,308.62 |
| **`Qwen3-32B` Dense Q4_K_M** (18.41 GiB) | `llama.cpp` | Lowest Peak Memory (≥5 tok/s) | `llamacpp_auto_fit` (`-fit on -fa on -lm mmap -ub 512 -t 8`) | 5.08 (±0.06) | 340.51 | 1,788.41 | **11,291 / 9,702** | 19,315.46 |

### 2.2 Key Cross-Strategy Findings Worth Highlighting in Phase 5 Report/Charts

1. **MoE vs. Dense Offload Chasm (`Qwen3-30B-A3B` vs. `Qwen3-32B` on 12 GB VRAM):** Both models are ~17–18.4 GiB on disk and exceed the RTX 5070's 12 GB VRAM by ~6+ GiB. Yet sparse MoE expert offloading (`-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0`) achieves **76.04 tok/s** decode — **13.7× faster** than dense `Qwen3-32B`'s best partial offload (**5.54 tok/s**), and even **1.14× faster** than dense `Qwen3-14B` fitting completely in VRAM (**66.69 tok/s**)!
2. **Stage 3 KV-Cache Quantization Layer Promotion Paid Off on Both Oversized Models:**
   - On `Qwen3-30B-A3B`: `f16` KV binary search bottomed out at `-ncmoe 23` (`73.40 tok/s`) and `-ncmoe 24` (`70.60 tok/s`). Quantizing KV to `q4_0` freed ~276 MiB VRAM, letting Stage 3 automatically promote 2 extra MoE layers onto GPU (`-ncmoe 24 → 22`) and hit **76.04 tok/s**.
   - On `Qwen3-32B`: `f16` KV hit `oom_vram` at `-ngl 34` (max `f16` was `-ngl 33` at `5.29 tok/s`). Quantizing KV to `q4_0` let Stage 3 promote `-ngl 32 → 34` cleanly and reach **5.54 tok/s**.
3. **Full 6-Strategy PyTorch/HF Spectrum on `Qwen/Qwen3-8B` (15.26 GiB BF16):**
   - `bnb_4bit`: **41.51 tok/s** (7,735 MiB VRAM; 2.57× slower decode than `llama.cpp` Q4_K_M's 106.49 tok/s)
   - `bnb_8bit`: **`oom_vram`** (auto-triggered `bnb_8bit_cpu_offload` fallback!)
   - `bnb_8bit_cpu_offload`: **4.40 tok/s** (with `quantized_fp8` KV; 4.33 tok/s default; 1,823 tok/s prefill; 9,195 MiB VRAM)
   - `accelerate_gpu_cpu` (probe): **2.04 tok/s** (9,380 MiB VRAM, 13,522 MiB RSS)
   - `accelerate_disk` (probe): **1.24 tok/s** (9,422 MiB VRAM, **7,728 MiB RSS** — 43% lower RAM than GPU+CPU)
   - `airllm` 4-bit layer streaming (probe): **0.28 tok/s** (**3,195 MiB** peak VRAM — runs 8B BF16 in ~1.8 GiB process VRAM!)
4. **MoE Expert Caching Sweep (`-cmoe` + `--moe-cache-mib`):** All experts on CPU (`-cmoe`) hit **42.04 tok/s** in just **2,821 MiB** total VRAM. Adding a too-small GPU expert cache (`2,095 MiB`) *hurt* decode to **30.85 tok/s** (cache thrashing), while `4,191 MiB` reached **46.46 tok/s** and `6,286 MiB` reached **58.08 tok/s** — still trailing static `-ncmoe 22` (**76.04 tok/s**).
5. **Dense Hybrid `-ncffn` vs. Layer-Wise `-ngl` (`Qwen3-32B`):** Binary search found `-ncffn 42` (`5.15 tok/s`, 11,616 MiB VRAM) vs. `-ngl 33` (`5.42 tok/s`, 11,630 MiB VRAM) and `-fit on` (`5.01–5.08 tok/s`) vs. CPU-only `-ngl 0` (`2.89 tok/s`).
6. **SMT / Thread Penalty on Ryzen 7 7800X3D (8C/16T):** Moving from 8 physical cores (`-t 8`) to 16 logical threads (`-t 16`) degraded offloaded decode by **-30%** on `Qwen3-30B-A3B` (`76.04 → 53.28 tok/s`) and **-25% to -30%** on `Qwen3-32B` (`5.52 → 4.13 tok/s`, `5.50 → 3.84 tok/s`).
7. **Load Mode (`-lm none` / `-lm mlock` vs. `-lm mmap`):** On `Qwen3-14B`, `-lm mlock`/`none` increased decode by **+11.4%** (`59.87 → 66.69 tok/s`) and cut host RSS by **-88.6%** (`9,046 → 1,032 MiB`). On `Qwen3-30B-A3B`, `-lm none` boosted prefill **+33%** (`1,097 → 1,463.61 tok/s`) and cut host RSS in half (`18,159 → 8,656 MiB`).
8. **Expected `error` Records Kept Honestly:** The 3 `error` records across `30B-A3B` (1) and `32B` (2) were all Stage 3 `-fa off` probes on configs that had already adopted `-ctk q4_0 -ctv q4_0`, where `llama.cpp` rejects V-cache quantization without Flash Attention (`-fa on`). All 18 `oom_vram` records cleanly document exact VRAM ceilings.

---

## 3. Live Code Fixes Made in `working/code/` (All Tested & Verified)

Real RTX 5070 execution caught 4 subtle issues, each fixed cleanly with regression tests:

1. **`working/code/src/offload_optimiser/optimizer.py` — `dense_full_gpu` uses `-ngl all` instead of `-ngl <n_layers>`:** On `llama-completion` build 13368, passing `-ngl 36` on 36-layer `Qwen3-8B` left `layer 0` on CPU (because `llama.cpp` counts `output.weight` as layer `n_layers + 1`), reducing decode from `111.19` to `97.51 tok/s` (-14%). Updated `dense_full_gpu` to use `n_gpu_layers="all"`, updated Stage 3 promotion to promote to `"all"` when `ngl + 2 > n_layers`, and tightened `uses_cpu_compute` to check `n_gpu_layers != "all"`.
2. **`working/code/src/offload_optimiser/optimizer.py` — MoE `--moe-cache-mib` headroom accounts for desktop VRAM:** Changed remaining VRAM computation to subtract total GPU `peak_vram_mb` (which includes desktop VRAM) from `vram_total_mb` rather than process-only `peak_vram_process_mb` from `vram_total_mb`.
3. **`working/code/src/offload_optimiser/backends/pytorch_worker.py` & `base.py` — `bnb_8bit` CPU-dispatch `ValueError` classified as `oom_vram`:** On `transformers==5.27.1` + `bitsandbytes==0.51.0`, when 8-bit `Qwen3-8B` exceeds free GPU VRAM, `from_pretrained` raises `ValueError("Some modules are dispatched on the CPU or the disk. Make sure you have enough GPU RAM... llm_int8_enable_fp32_cpu_offload=True")` before CUDA throws `OutOfMemoryError`. Classifying this as `oom_vram` enabled `AutoOptimizer` to automatically trigger its `bnb_8bit_cpu_offload` fallback (which ran cleanly at 4.40 tok/s).
4. **`working/code/src/offload_optimiser/gguf_probe.py` — Local HF model directory `filename`:** Set `probe_hf_config` `filename=model_dir.name` (e.g. `Qwen3-8B-HF`) instead of `"config.json"`, improving `run_id` readability and `offload-opt analyze` multi-target grouping labels.
5. **Regression tests added** in `working/code/tests/test_optimizer.py`, `working/code/tests/test_pytorch_hf.py`, and `working/code/tests/test_gguf_probe.py`.

---

## 4. Done When Checklist (Verified on Real Artifacts)

- [x] `working/benchmarks/hardware-linux-rtx5070.json` captured live via `working/benchmarks/.venv/bin/offload-opt profile --json > working/benchmarks/hardware-linux-rtx5070.json` and validated with `python3 -m json.tool`.
- [x] `working/benchmarks/.venv` created via `uv venv --python 3.12 working/benchmarks/.venv` with `torch==2.11.0+cu128`, `transformers==5.27.1`, `accelerate==1.16.0`, `bitsandbytes==0.51.0`, `huggingface_hub==2.8.0`, `psutil==7.2.2`, `airllm==4.0.1`, and editable `offload-optimiser`; verified `torch.cuda.is_available() == True` on `NVIDIA GeForce RTX 5070` (`cap: (12, 0)`). System Python 3.14 untouched.
- [x] All 5 ungated Apache-2.0 models downloaded to `working/benchmarks/models/` (gitignored, verified via `git check-ignore`) and cataloged with exact HF repo ID, commit SHA, filename, direct URL, byte size, and SHA-256 (all 4 GGUFs) in `working/benchmarks/models-manifest.json` (JSON-validated).
- [x] Real `offload-opt optimize` runs completed for all 5 models with crash-safe raw JSONL in `working/benchmarks/raw/` — all 137 records passed strict `load_jsonl_records(..., strict=True)` schema v1.0 validation:
  - `working/benchmarks/raw/linux-rtx5070-qwen3-8b-gguf.jsonl` (24 records: 24 ok)
  - `working/benchmarks/raw/linux-rtx5070-qwen3-8b-hf.jsonl` (12 records: 11 ok, 1 `oom_vram`)
  - `working/benchmarks/raw/linux-rtx5070-qwen3-14b-gguf.jsonl` (24 records: 24 ok)
  - `working/benchmarks/raw/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl` (36 records: 29 ok, 6 `oom_vram`, 1 `error`)
  - `working/benchmarks/raw/linux-rtx5070-qwen3-32b-gguf.jsonl` (41 records: 28 ok, 11 `oom_vram`, 2 `error`)
- [x] Combined & per-model Pareto analysis generated via `offload-opt analyze` into `working/benchmarks/summary-linux-rtx5070.md` and `working/benchmarks/summary-linux-rtx5070.json` (both inspected and JSON-validated).
- [x] Reproducible shell script saved at `working/benchmarks/run-linux-rtx5070.sh` (`chmod +x`, verified with `bash -n` and `--help`).
- [x] Full unit test suite re-run after all `working/code/` edits: **55/55 tests passed** in both `working/benchmarks/.venv/bin/python` (3.12.13, `4.847s`) and system `python3` (3.14, `2.193s`) with 0 failures.
- [x] Result written to `agy-kit/tasks/006-phase4-linux-benchmarks.result.md`, `done:` logged to `agy-kit/STATUS.md`, and lead pinged.

---

## 5. What Could Not Be Checked / Deferred Scope

- **MacBook (8 GB M2) & iPhone 15 (6 GB A16) benchmarks:** Deferred by explicit user decision (`"Linux PC only for now — do MacBook & iPhone 15 after PC results are in"`).
- **End-to-end execution of `run-linux-rtx5070.sh` as a single monolithic run:** Syntax-checked with `bash -n` and `--help`; each individual command inside the script was executed live during the Phase 4 runs above.

## 6. Open Questions

- None. Ready for `oo-checker` review and/or MacBook + iPhone 15 Phase 4 follow-up.
