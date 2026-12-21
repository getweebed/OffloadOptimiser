# OffloadOptimiser Benchmark Plan & Optimizer Search Strategy (v1)

**Date:** 2026-12-22 · **Author:** `oo-researcher`  
**Purpose:** Concrete open-weight test matrix, exact metrics, JSON result schema, and pruned auto-optimizer search strategy for `oo-builder`.

> **Honesty / verification note:** Hugging Face (`huggingface.co`) returned HTTP 403 anonymous rate-limiting to Jina on 2026-12-22, so exact repo file bytes and file lists could **not** be opened directly from HF. Model licenses, ungated status, and approximate `Q4_K_M` / `BF16` sizes below come from search results and are marked `[UNVERIFIED: verify exact HF repo filename, byte size & SHA-256 at download time]`. **Never** record estimated sizes or tok/s as benchmark results.

---

## 1. Target Hardware Matrix & Memory Ceilings

| Device | CPU / GPU | Memory | Practical Offload Budget (Estimated) | Stress Goal |
|---|---|---|---|---|
| **Linux PC** | Ryzen 7 7800X3D (8C/16T) · RTX 5070 12 GB VRAM | 32 GB DDR5 (2×16 GB) | ~10.5–11.0 GB usable VRAM (leave 1–1.5 GB headroom); ~24–26 GB usable system RAM | Test **every** offload mode: `-ngl`, `-ncffn`, `-cmoe`/`-ncmoe`, `--moe-cache-mib`, `-ctk/-ctv`, `-fa`, `-lm`, `accelerate` GPU/CPU/disk, `bnb` 4-bit/8-bit, `AirLLM`. |
| **MacBook** *(TBC)* | Apple M2 *(TBC)* | 8 GB Unified RAM | ~5.0–5.5 GB GPU working set before macOS pressure (`[UNVERIFIED: check ggml_metal_init log]`) | Test unified-memory limits: `llama.cpp` Metal (`-ngl`, `-ctk/-ctv`, `-fa`, `-lm mmap/none`, `-c`) vs. `mlx-lm` (`--max-kv-size`, `--prefill-step-size`). |
| **iPhone 15** | Apple A16 Bionic (5-core GPU) | 6 GB RAM | ~3.0 GB default; **~4.1 GB with `increased-memory-limit`** *(inferred from iPhone 13 Pro 6 GB measurement in PocketPal PR #651 — `[UNVERIFIED]` on iPhone 15)* | Test mobile GGUF sizing, KV-cache/context limits, Jetsam stability, and thermal throttling via PocketPal AI / MLC Chat. |

---

## 2. Test Model Suite (Freely Downloadable, Ungated, Dense + MoE)

All selected models are **ungated** Apache-2.0 (or DeepSeek permissive license for DeepSeek-V2-Lite) so anyone reproducing the portfolio repo can download them without HF login approval. *(Verify exact file sizes & download URLs when fetching.)*

### 2.1 Dense Models

| Model | Params | License / Gated? | Approx. Size (`[UNVERIFIED]`) | Target Device(s) | Why It Stresses That Device |
|---|---|---|---|---|---|
| **`Qwen/Qwen3-1.7B`** (GGUF `Q4_K_M` + BF16) | 1.7B dense | Apache 2.0, ungated | ~1.1–1.3 GiB (`Q4_K_M`), ~3.45 GB (`BF16`) | iPhone 15, MacBook 8 GB | Fast baseline that fits comfortably everywhere; isolates KV-cache/FA/batch/thermal effects. |
| **`HuggingFaceTB/SmolLM2-1.7B-Instruct`** (GGUF `Q4_K_M`) | 1.7B dense | Apache 2.0, ungated | ~1.0–1.1 GiB (`Q4_K_M`) | iPhone 15 | Cross-architecture mobile check (Llama-style dense, well-supported across PocketPal/llama.cpp). |
| **`Qwen/Qwen3-4B`** (GGUF `Q4_K_M` + BF16) | 4B dense | Apache 2.0, ungated | ~2.3–2.5 GiB (`Q4_K_M`), ~7.5–8.0 GB (`BF16`) | iPhone 15 (**stress!**), MacBook 8 GB | **iPhone 15 ceiling test:** tests whether `Q4_K_M` + small context (`-c 1024–2048`) + `q8_0`/`q4_0` KV survives Jetsam. Comfortable on 8 GB MacBook. |
| **`Qwen/Qwen3-8B`** (GGUF `Q4_K_M` + BF16) | 8B dense | Apache 2.0, ungated | ~4.7–5.0 GiB (`Q4_K_M`), ~16.0 GB (`BF16`) | MacBook 8 GB (**stress!**), Linux PC (PyTorch/HF **stress!**) | **MacBook 8 GB ceiling test:** `Q4_K_M` pushes right against ~5.3 GB Metal cap + OS RAM. **Linux PC PyTorch/HF test:** `BF16` (~16 GB) exceeds 12 GB VRAM, cleanly testing `accelerate` GPU+CPU offload vs. `bnb` 4-bit/8-bit! |
| **`Qwen/Qwen3-14B`** (GGUF `Q4_K_M` + `Q8_0` or `BF16`) | 14B dense | Apache 2.0, ungated | ~8.4–9.0 GiB (`Q4_K_M`), ~29.5 GB (`BF16`) | Linux PC (**stress!**) | `Q4_K_M` (~9 GB) **fits VRAM at short context, spills at long context** (great for KV-quant + `-fa` + `-ub`!). `BF16` (~29.5 GB) exceeds **both** 12 GB VRAM and comfortably stresses 32 GB RAM (`accelerate` CPU/disk offload & `AirLLM`). |
| **`Qwen/Qwen3-32B`** (GGUF `Q4_K_M`) | 32B dense | Apache 2.0, ungated | ~18.4 GiB (`Q4_K_M`) | Linux PC (**heavy offload!**) | Exceeds RTX 5070 12 GB VRAM **by ~6+ GiB**, while fitting in 32 GB system RAM — the textbook showcase for `-ngl`, `-ncffn`, `-lm mmap/none/mlock`, and `AirLLM` comparison! |

### 2.2 Mixture-of-Experts (MoE) Models

| Model | Params (Total / Active) | License / Gated? | Approx. Size (`[UNVERIFIED]`) | Target Device(s) | Why It Stresses That Device |
|---|---|---|---|---|---|
| **`allenai/OLMoE-1B-7B-0125-Instruct`** (GGUF `Q4_K_M`) | ~7B total / ~1B active | Apache 2.0, ungated | ~4.2 GB (`Q4_K_M`) | MacBook 8 GB (**MoE stress!**), iPhone 15 (**optional extreme test!**) | Smallest mainstream open MoE. Tests MoE memory footprint vs. active-param speed on unified memory / phone. |
| **`deepseek-ai/DeepSeek-V2-Lite-Chat`** (GGUF `Q4_K_M`) | ~16B total / ~2.4B active | DeepSeek license, ungated | ~10.4 GB (`Q4_K_M`) | Linux PC (**optional MLA+MoE test**) | Near-12 GB edge case with MLA attention; check `llama.cpp` support on installed version before including. |
| **`Qwen/Qwen3-30B-A3B`** (GGUF `Q4_K_M` + optional `Q3_K_M`/`Q2_K`) | ~30B total / ~3B active | Apache 2.0, ungated | ~17.4–18.6 GiB (`Q4_K_M`) | Linux PC (**flagship MoE offload!**) | **The star showcase model for RTX 5070 12 GB + 32 GB RAM!** Too big for VRAM alone, fits system RAM easily: showcases `-ngl` vs. `-cmoe` vs. `-ncmoe` vs. `--moe-cache-mib` vs. `--moe-cache-fit` vs. `-ot exps=CPU`! *(Expected dramatic speedup over dense 32B due to only ~3B active params per token.)* |

**Recommended minimal portfolio run set (if download time/disk is tight):**
- **PC (RTX 5070 12 GB):** `Qwen3-8B` (HF BF16 + GGUF), `Qwen3-14B` (GGUF Q4_K_M), `Qwen3-32B` (GGUF Q4_K_M), `Qwen3-30B-A3B` (GGUF Q4_K_M).
- **MacBook (8 GB):** `Qwen3-1.7B` (Q4_K_M), `Qwen3-4B` (Q4_K_M), `Qwen3-8B` (Q4_K_M), `OLMoE-1B-7B-0125-Instruct` (Q4_K_M).
- **iPhone 15 (6 GB):** `Qwen3-1.7B` (Q4_K_M), `SmolLM2-1.7B-Instruct` (Q4_K_M), `Qwen3-4B` (Q4_K_M), optionally `OLMoE-1B-7B-0125-Instruct` (Q4_K_M).

*(Note: verify exact HF quant provider repo IDs—e.g. `Qwen/Qwen3-*-GGUF`, `unsloth/*`, `lmstudio-community/*`, `bartowski/*`, `HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF`—at download time and record exact file name, URL, byte size, and SHA-256 in the benchmark metadata.)*

---

## 3. Metrics to Capture & Measurement Protocol

### 3.1 Required Metrics (Every Run)

| Metric | Unit | Definition / How to Measure |
|---|---|---|
| **Prefill throughput (`pp_tps`)** | tok/s | Prompt processing speed at fixed prompt lengths (default: `512` tokens; long-context stress: `2048` / `4096` tokens). From `llama-bench` (`avg_ts` where `n_prompt>0`), `llama-cli --perf`, or PyTorch timed forward pass (`torch.cuda.synchronize()` before/after!). |
| **Decode throughput (`tg_tps`)** | tok/s | Token generation speed over fixed output (default: `128` tokens; optionally `256` on fast configs). Exclude prompt/load/sampling where noted. |
| **TTFT (`ttft_ms`)** | ms | Time To First Token after prompt submission (excludes one-time model load; record `load_time_s` separately!). In `PyTorch/HF`, time until first generated token with `max_new_tokens=1` or streamer callback. In `llama.cpp`, measure via `llama-server` streaming SSE or `llama-cli` prompt-eval timing. |
| **Cold load time (`load_time_s`)** | s | Process launch → model ready for first prompt. Separates `mmap` instant startup vs. `none`/`mlock`/AirLLM sharding. |
| **Peak VRAM (`peak_vram_mb`)** | MiB | Linux NVIDIA: NVML (`pynvml`) polling at 50–100 ms intervals + PyTorch `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` where applicable. Record **both** process-allocated and total GPU used (to spot CUDA context overhead). Apple Silicon: `recommendedMaxWorkingSetSize` + active Metal wired/resident memory if readable. |
| **Peak system RAM / RSS (`peak_rss_mb`)** | MiB | Peak resident set size via `psutil` / `/proc/<pid>/status` `VmHWM` (Linux) or `rusage.ru_maxrss` (macOS; note bytes on macOS vs. KiB on Linux!). Also record **swap delta** (`swap_used_delta_mb`). |
| **Disk I/O (`disk_read_mb`)** | MiB | Critical for `mmap`, `dio`, `accelerate` disk offload, and `AirLLM`. Read from `/proc/<pid>/io` `read_bytes` (Linux) when permitted. |
| **Stability / status (`status`)** | enum | `ok`, `oom_vram`, `oom_ram`, `jetsam_kill`, `timeout`, `unsupported_flag`, `error`. Record exit code, stderr snippet, and partial timings if aborted mid-run. |
| **Thermal / variance** | `stddev`, `notes` | Run `1` warmup + `3` repetitions (or `5` for fast baselines; `1` for very slow disk/AirLLM runs, flagged explicitly). On iPhone 15 / fanless MacBook, log battery/charging state and run back-to-back cooldown delay (e.g. `15–30 s`) so thermal throttling is visible. |

### 3.2 Standardized Prompt & Decoding Rules
- Fixed deterministic prompt text (seeded / checked into `working/benchmarks/prompts/`), greedy decoding (`temperature=0`, `top_k=1` or fixed seed) so runs are comparable across configs and backends.
- Always record **actual context length** (`ctx_size`) and **prompt length** (`n_prompt`) + **KV cache depth** (`n_depth`, if testing filled context).
- Note explicitly in reports when `llama-bench` omits tokenization/sampling vs. `llama-cli`/`llama-server`/`PyTorch` end-to-end timings.

---

## 4. Recommended JSON Result Schema (`oo-builder`)

One JSON object per line (**JSONL**) stored under `working/benchmarks/raw/<device>-<date>.jsonl` (easy to append crash-safely so an OOM never corrupts prior runs!).

> **Illustrative schema example only:** All numeric values below are **placeholder mock values** showing field types and units — **not** measured benchmark results.

```json
{
  "schema_version": "1.0",
  "run_id": "20261222T120000Z-pc-qwen3-30b-a3b-llamacpp-ncmoe18",
  "timestamp_utc": "2026-12-22T12:00:00Z",
  "device": {
    "id": "linux-pc-rtx5070",
    "os": "linux",
    "cpu": "AMD Ryzen 7 7800X3D",
    "cpu_cores_physical": 8,
    "cpu_threads": 16,
    "gpu": "NVIDIA GeForce RTX 5070",
    "vram_total_mb": 12227,
    "ram_total_mb": 32768,
    "driver_or_os_ver": "string",
    "power_state": "ac"
  },
  "backend": {
    "name": "llama.cpp",
    "tool": "llama-cli",
    "version": "build-XXXX / commit-hash",
    "extra_libs": {}
  },
  "model": {
    "repo_id": "Qwen/Qwen3-30B-A3B-GGUF",
    "filename": "Qwen3-30B-A3B-Q4_K_M.gguf",
    "architecture": "moe",
    "params_total_b": 30.0,
    "params_active_b": 3.0,
    "quant": "Q4_K_M",
    "file_size_bytes": 0,
    "sha256": "string-or-null"
  },
  "config": {
    "strategy": "moe_partial_cpu",
    "ctx_size": 4096,
    "n_prompt": 512,
    "n_gen": 128,
    "n_depth": 0,
    "params": {
      "n_gpu_layers": "all",
      "n_cpu_moe": 18,
      "moe_cache_mib": 0,
      "cache_type_k": "f16",
      "cache_type_v": "f16",
      "flash_attn": "on",
      "load_mode": "mmap",
      "batch_size": 2048,
      "ubatch_size": 512,
      "threads": 8,
      "fit": "off"
    },
    "command": "exact reproducible command string"
  },
  "workload": {
    "prompt_id": "bench-512-v1",
    "warmup_runs": 1,
    "repetitions": 3,
    "timeout_s": 300,
    "temperature": 0.0
  },
  "metrics": {
    "status": "ok",
    "exit_code": 0,
    "error_message": null,
    "load_time_s": 4.21,
    "pp_tps_mean": 412.3,
    "pp_tps_stddev": 8.1,
    "pp_tps_samples": [405.0, 411.2, 420.7],
    "tg_tps_mean": 28.4,
    "tg_tps_stddev": 0.5,
    "tg_tps_samples": [27.9, 28.5, 28.8],
    "ttft_ms_mean": 1241.0,
    "ttft_ms_samples": [1260.0, 1235.0, 1228.0],
    "peak_vram_mb": 10842,
    "peak_vram_process_mb": 10410,
    "peak_rss_mb": 19520,
    "swap_used_delta_mb": 0,
    "disk_read_mb": 18400
  },
  "notes": "Placeholder example structure only — replace with real measurements."
}
```

---

## 5. Auto-Optimizer Search-Space & Pruning Strategy

Brute-forcing the Cartesian product of (`-ngl` × `-ncmoe`/`-ncffn` × `--moe-cache-mib` × `-ctk/-ctv` × `-fa` × `-lm` × `-b/-ub` × `-t`) would easily exceed **1,000+ runs** per model and waste hours hitting OOMs. Use a **4-stage pruned pipeline** (typically ~15–30 measured runs per model!):

### Stage 0 — Hardware & Model Probe (Zero Inference Cost)
- Detect GPU VRAM free (`nvidia-smi` / NVML), system RAM free, CPU physical vs. logical cores, available disk space (for AirLLM/disk offload), and supported backend CLI flags (`--help` parser so unavailable flags are skipped cleanly).
- Parse GGUF metadata header (layer count `L`, architecture dense vs. MoE, `n_expert`, KV head dimensions) or HF `config.json`.
- **Feasibility pre-filter:**
  - If `weights_bytes + kv_est_bytes + compute_margin_bytes > free_ram + free_vram`: skip pure RAM/VRAM configs; mark only **disk-offload / AirLLM / mmap+lazy** candidates eligible.
  - Set `safety_margin` (default: **1,024 MiB** VRAM, **2,048 MiB** RAM on PC; **1,500–2,000 MiB** unified RAM on 8 GB MacBook).

### Stage 1 — Coarse Baseline & Built-In Auto-Fit
- Run 1–2 anchor baselines:
  - `llama.cpp`: `-fit on` (default heuristic) **and** pure-CPU (`-ngl 0`) if model fits RAM (establishes lower bound).
  - `PyTorch/HF`: `bnb 4-bit NF4` (if fits VRAM), else `accelerate device_map="auto"` with `max_memory` leaving 1.5 GiB GPU headroom.

### Stage 2 — Binary Search on the Dominant Offload Boundary (Critical!)
Throughput is strongly dominated by **how much of the model stays in fast VRAM**. Binary-search the *maximum non-OOM* setting instead of stepping by 1:
- **Dense `llama.cpp` models:**
  1. Binary search max `-ngl ∈ [0, L]` (with `-fa on`, `-ctk f16 -ctv f16`, `-fit off`). (~`log2(L)` ≈ 5–6 probes!)
  2. Compare top `-ngl` vs. **hybrid `-ncffn`** (dense FFN on CPU, attention kept on GPU — binary search min `-ncffn ∈ [0, L]`, keeping `-ngl all`).
- **MoE `llama.cpp` models:**
  1. Binary search min `-ncmoe ∈ [0, L]` with `-ngl all` (keeps *all* attention + as many layers' experts as fit on GPU!).
  2. Compare `-cmoe` + `--moe-cache-mib` (test `25%`, `50%`, `75%` of remaining free VRAM) and `--moe-cache-fit`.
  3. Test `-ot exps=CPU` equivalence only if `-cmoe` differs on the build.
- **PyTorch/HF models:**
  - Sweep only 3–4 viable strategies: `bnb-4bit (nf4, double_quant, bf16 compute)`, `bnb-8bit (+ fp32 CPU offload only if OOM)`, `accelerate` (`max_memory` GPU+CPU, then GPU+CPU+disk with `offload_folder`), and `AirLLM` (`compression='4bit'`/`'8bit'`, **opt-in / only when `--include-extreme` or model exceeds RAM+VRAM** due to disk space & speed cost).

### Stage 3 — Local Coordinate Refinement on Top-2 Candidates Only
Fix the winning offload layout from Stage 2 and sweep **one factor at a time** (coordinate descent, ~10–14 runs total):
1. **KV cache type** (if VRAM-tight or context ≥ 4096): `f16` → `q8_0` → `q4_0` (re-check whether smaller KV lets you promote 1–3 more layers / fewer `-ncmoe`!).
2. **Flash Attention:** `on` vs. `off` (keep winner).
3. **Load mode:** `mmap` vs. `none` vs. `mlock` (only if RAM comfortably exceeds model size!).
4. **Threads (whenever CPU runs layers/experts):** `[physical/2, physical, logical]` (e.g., `4, 8, 16` on 7800X3D).
5. **Micro-batch (`-ub`):** `[128, 256, 512, 1024]` (matters most for prefill/TTFT and peak scratch VRAM).

### Stage 4 — Early-Abort, OOM Pruning & Pareto Selection
- **Monotonic OOM pruning:** If `N` GPU layers OOMs VRAM at a fixed `(ctx, ubatch, kv_type)`, immediately mark all `> N` GPU layers infeasible without launching them.
- **Strict subprocess timeouts + kill-tree cleanup:** Default `60 s` for Stage 2 probes (1 warmup + 1 short run: `pp=128, tg=32`), `300 s` for Stage 3/final verification (`pp=512, tg=128`, 1 warmup + 3 reps).
- **Pareto output (not just one blind winner!):** Report best config under **3 explicit objectives**:
  1. **Fastest interactive decode** (`max tg_tps`, subject to `status == ok` & safety margin).
  2. **Fastest prompt / lowest TTFT** (`max pp_tps` / `min ttft_ms`).
  3. **Lowest peak memory** (`min peak_vram_mb` / `peak_rss_mb`) while staying usable (e.g., `>= 5 tok/s` if possible).

### Cross-Device Practical Notes for `oo-builder`
- **Linux PC & MacBook:** Automated directly via the OffloadOptimiser CLI.
- **iPhone 15:** Cannot run the Python CLI natively without jailbreak/Xcode sideload harness. Provide a lightweight **manual benchmark checklist + JSON import helper** so the user's real PocketPal AI / MLC Chat runs are recorded in the exact same JSONL schema (with `backend.tool: "pocketpal-ai"` and explicit `notes` documenting manual timing/screenshot capture).
