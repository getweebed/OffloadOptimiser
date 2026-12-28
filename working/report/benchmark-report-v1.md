# OffloadOptimiser Technical Benchmark Report (v1)

**Date:** 2026-12-28 · **Author:** `oo-builder` · **Dataset:** 229 real hardware runs (`184 ok`, `19 oom_vram`, `19 timeout`, `7 error`) across 3 constrained hardware tiers  
**Raw Data:** `working/benchmarks/raw/*.jsonl` (10 Schema v1.0 files) · **Chart Generator:** `working/report/generate_charts.py`

> **Verification & Honesty Statement**
> - Every performance metric, memory reading, failure count, and CLI command in this report comes directly from executed hardware runs recorded in `working/benchmarks/raw/*.jsonl` and audited in `agy-kit/tasks/007-review-linux-benchmarks.result.md` and `agy-kit/tasks/011-review-phase4b-benchmarks.result.md`.
> - **Verified facts** (measured timings, hardware specs, primary-source backend flags) are strictly separated from **engineering commentary & recommendations** (labeled explicitly). Anything not measured on physical hardware is marked `[UNVERIFIED]`.

---

## 1. Executive Summary

Running modern open-weight LLMs on consumer hardware quickly collides with memory walls: a 12 GB discrete GPU cannot hold an 18 GiB 32B quantized model, an 8 GB unified-memory laptop triggers swap thrashing on a 4.7 GiB 8B model, and a 6 GB smartphone enforces strict OS memory ceilings (iOS Jetsam). Default runtime heuristics (such as `llama.cpp`'s `-fit on` or Hugging Face `accelerate`'s `device_map="auto"`) often leave substantial throughput on the table—or collapse into swap thrashing.

**OffloadOptimiser** profiles host hardware, probes model metadata (GGUF headers or Hugging Face `config.json`), runs a 4-stage pruned search with monotonic OOM pruning across `llama.cpp` and `PyTorch / HuggingFace`, and emits a non-dominated **Pareto frontier** (Fastest Decode, Fastest Prefill / Lowest TTFT, Lowest Peak Memory) with exact reproducible commands.

![Cross-Device Constrained-Hardware Landscape](charts/v1/chart-05-cross-device-overview-v1.png)

### Headline Cross-Device Findings

| Device Tier | Model (Quant, Size) | Arch | Baseline (tok/s) | Best Verified (tok/s) | Speedup vs. Base | Winning Strategy & Key Flags | Peak Mem |
|---|---|---|---:|---:|---:|---|---|
| **Linux RTX 5070 12 GB** | `Qwen3-8B` (Q4_K_M, 4.68 GiB) | Dense | 105.59 (`auto-fit`) | **106.49** ± 0.27 | 1.01× | `llamacpp_auto_fit` (`-fit on -lm mlock -ub 128`) | 6,498 MiB VRAM |
| **Linux RTX 5070 12 GB** | `Qwen3-8B` (HF BF16, 15.26 GiB) | Dense | 2.04† (`accel GPU+CPU`) | **41.51** ± 0.16 | **20.3×** | `bnb_4bit` (NF4 double-quant, BF16 compute) | 7,735 MiB VRAM |
| **Linux RTX 5070 12 GB** | `Qwen3-14B` (Q4_K_M, 8.38 GiB) | Dense | 61.98 (`auto-fit`) | **66.69** ± 0.02 | 1.08× | `llamacpp_auto_fit` (`-fit on -lm mlock`) | 10,529 MiB VRAM |
| **Linux RTX 5070 12 GB** | `Qwen3-30B-A3B` (Q4_K_M, 17.28 GiB) | **MoE** | 68.73† (`auto-fit`) | **76.04** ± 0.05 | **1.11×** *(3.20× vs CPU)* | `moe_partial_cpu` (`-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0`) | 11,672 MiB VRAM |
| **Linux RTX 5070 12 GB** | `Qwen3-32B` (Q4_K_M, 18.40 GiB) | Dense | 5.08 (`auto-fit`) | **5.54** ± 0.08 | 1.09× | `dense_partial_ngl` (`-ngl 34 -ctk q4_0 -ctv q4_0 -t 4`) | 11,619 MiB VRAM |
| **MacBook Air M2 8 GB** | `Qwen3-1.7B` (Q4_K_M, 1.19 GiB) | Dense | 14.96† *(19.09 3-rep)* | **24.15** ± 0.88 | **1.61×** *(1.27×)* | `dense_full_gpu` (`-ngl all -ctk q8_0 -ctv q8_0 -ub 256`) | 1,622 MiB RSS |
| **MacBook Air M2 8 GB** | `Qwen3-4B` (Q4_K_M, 2.33 GiB) | Dense | 8.92† *(5.89 3-rep)* | **11.91** ± 0.19 | **1.34×** *(2.02×)* | `dense_full_gpu` (`-ngl all -ctk f16 -ctv f16 -ub 512`) | 3,123 MiB RSS |
| **MacBook Air M2 8 GB** | `Qwen3-8B` (Q4_K_M, 4.68 GiB) | Dense | 0.20† (`auto-fit`) | **2.01** ± 0.89 | **10.1×** | `dense_partial_ngl` (`-ngl 2 -ub 128`, 3-rep rescued) | 4,888 MiB RSS |
| **MacBook Air M2 8 GB** | `OLMoE-1B-7B` (Q4_K_M, 3.92 GiB) | **MoE** | 5.00† (`auto-fit`) | **30.46** ± 4.36 | **6.1×** | `moe_full_gpu` (`-ngl all -ctk q8_0 -ctv q8_0 -lm none -ub 256`) | 4,316 MiB RSS |
| **iPhone 15 6 GB** | `Qwen3-1.7B` (Q4_K_M, 1.19 GiB) | Dense | 24.46 (`CPU-only`) | **35.09** ± 1.43 | **1.43×** | `mobile_metal_kv_q8` (`ngl=99, q8_0 KV, ctx 2048`) | — *(iOS sandbox)* |
| **iPhone 15 6 GB** | `SmolLM2-1.7B` (Q4_K_M)‡ | Dense | — | **34.20** *(n=1)* | — | `mobile_metal_gguf` (`ngl=99, f16 KV, ctx 2048`) | — *(iOS sandbox)* |
| **iPhone 15 6 GB** | `Qwen3-4B` (Q4_K_M, 2.33 GiB)‡ | Dense | 14.45 *(ctx 2048, n=1)* | **14.99** *(n=1)* | 1.04× | `mobile_metal_ctx1024_kv_q4` (`ngl=99, q4_0 KV, ctx 1024`) | — *(iOS sandbox)* |

*Notes: †Stage-1 1-rep `128/32` probe baseline (used where default `auto-fit` or `accelerate` was outperformed before Stage-3 refinement; MacBook 1.7B & 4B Stage-3 3-rep `fit-on` numbers are shown in parentheses). ‡iPhone 15 `SmolLM2-1.7B` and `Qwen3-4B` were captured with `repetitions: 1` (single timed run after warmup); `SmolLM2-1.7B` records `file_size_bytes: 0` in the recorded JSON metadata.*

### Five Key Empirical Takeaways

1. **Sparse MoE shatters the discrete VRAM and unified-RAM walls:** On the 12 GB RTX 5070, 17.28 GiB `Qwen3-30B-A3B` (3.3B active) reaches **76.04 tok/s** via `-ncmoe 22 + q4_0 KV`—**13.7× faster** than 18.40 GiB dense `Qwen3-32B` (**5.54 tok/s**) on the exact same GPU and RAM. On the 8 GB MacBook Air M2, 3.92 GiB `OLMoE-1B-7B` hits **30.46 tok/s**, running **2.56× faster** than the smaller 2.33 GiB dense `Qwen3-4B` (**11.91 tok/s**).
2. **Quantizing KV cache unlocks extra GPU layers ("KV Promotion"):** Dropping KV cache from `f16` to `q4_0` rarely helps when a model already fits comfortably in VRAM (it cost `-1.5%` to `-2.3%` decode on `Qwen3-8B` and `Qwen3-14B`). However, right at the 12 GB VRAM wall, `q4_0` KV freed enough memory to promote **1–2 additional layers** onto the RTX 5070 (`-ncmoe 24 → 22` on `Qwen3-30B-A3B`, jumping from `72.00` to `76.04 tok/s`; `-ngl 32 → 34` on `Qwen3-32B`, jumping from `5.19` to `5.52 tok/s` at `-t 8` and reaching `5.54 tok/s` with `-t 4`).
3. **CPU thread count is a critical trap on both x86 SMT and Apple Silicon heterogeneous cores:** Whenever CPU executes offloaded layers or experts, using all logical threads severely hurts performance:
   - On **Apple M2 (4P + 4E)** with `OLMoE-1B-7B -ncmoe 1`, restricting threads to the 4 Performance cores (`-t 4`) jumped decode from **7.02 tok/s (`-t 8`) to 22.16 tok/s (`-t 4`) — a 3.16× speedup** by eliminating E-core barrier stragglers.
   - On **Ryzen 7 7800X3D (8C / 16T)**, oversubscribing SMT (`-t 16`) slashed `Qwen3-30B-A3B` (`-ncmoe 22`) from **76.04 tok/s (`-t 8`) down to 53.28 tok/s (`-t 16`, `-30%`)**, and cut `Qwen3-32B` (`-ngl 33`) from **5.50 tok/s (`-t 8`) down to 3.84 tok/s (`-t 16`, `-30%`)**.
4. **On 8 GB unified RAM, `llama.cpp -fit on` can leave 1.3×–10.1× on the table:** Default `-fit on` throttled `OLMoE-1B-7B` to `5.00 tok/s` vs. `30.46 tok/s` with explicit `-fit off -ngl all -ctk q8_0 -ctv q8_0 -lm none -ub 256` (`6.1×`), and crawled at `0.20 tok/s` on `Qwen3-8B` vs. `2.01 tok/s` with `-ngl 2 -ub 128` (`10.1×`).
5. **Quantization beats PCIe/disk streaming in PyTorch/HF by an order of magnitude:** Running 15.26 GiB BF16 `Qwen3-8B` on a 12 GB RTX 5070 via `bitsandbytes` 4-bit NF4 reached **41.51 tok/s**—**9.4× faster** than 8-bit FP32 CPU offload (`4.40 tok/s`), **20.3× faster** than `accelerate` GPU+CPU (`2.04 tok/s`), **33.5× faster** than `accelerate` disk offload (`1.24 tok/s`), and **148× faster** than `AirLLM` 4-bit layer streaming (`0.28 tok/s`, though AirLLM used only `3,195 MiB` total / `1,784 MiB` process VRAM).

---

## 2. Hardware & Software Testbeds

All hardware profiles were captured via `offload-opt profile --json` (Linux & macOS) or device specs + PocketPal AI settings (iOS). No personal host identifiers, serial numbers, UUIDs, or home directory paths are included.

| Property | Linux PC (`linux-rtx5070`) | Laptop (`macbook-m2-8gb`) | Phone (`iphone-15`) |
|---|---|---|---|
| **CPU** | AMD Ryzen 7 7800X3D (8C / 16T, x86_64) | Apple M2 (8C / 8T: 4P + 4E, arm64) | Apple A16 Bionic (6C / 6T, arm64) |
| **GPU** | NVIDIA GeForce RTX 5070 (Discrete) | Apple M2 Unified Metal GPU | Apple A16 5-core GPU (Metal) |
| **VRAM / Unified Memory** | **12,227 MiB** VRAM (`10,793 MiB` free at idle; ~1.0–1.4 GiB Linux display compositor baseline) | **8,192 MiB** Unified RAM (`2,558 MiB` free at AC profile; `4,096 MiB` swap) | **6,144 MiB** Unified RAM (iOS Jetsam per-app ceiling; exact MB not exposed by app) |
| **System RAM** | 31,190 MiB DDR5 (`24,607 MiB` available; `31,189 MiB` swap) | Shared 8,192 MiB pool | Shared 6,144 MiB pool |
| **OS & Driver** | Linux 7.3.10 (CachyOS, glibc 2.44) · NVIDIA Driver `620.85.02` | macOS `27.3` | iOS `27.3.1` |
| **Power State During Runs** | AC power (all 137 runs) | Mixed (per session log — see Section 5.1) | Battery (all 6 runs) |
| **`llama.cpp` Runtime** | `llama-completion` `v1.2.0-dev` (build `13368`, commit `7b923e60af`) | `llama-completion` `v1.2.0` (build `13368`, commit `7b923e60a`) | PocketPal AI `v1.25.1 (163)` (`llama.cpp`/`llama.rn` Metal backend) |
| **`PyTorch / HF` Runtime** | PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `airllm 4.0.1` | Not installed (Metal `llama.cpp` focus) | Not applicable on iOS |

### Verified Model Suite

All tested models are **ungated, Apache-2.0 licensed** checkpoints pinned by exact Hugging Face commit SHA and file byte size (recorded in `working/benchmarks/models-manifest.json`, `models-manifest-macbook.json`, and `iphone15-results.json`).

| Model | Repo ID | Architecture | Params (Total / Active) | Format & Quant | Exact Size (GiB / Bytes) | Tested On |
|---|---|---|---:|---|---|---|
| `Qwen3-1.7B` | `ggml-org/Qwen3-1.7B-GGUF` *(Mac)* / `Qwen/Qwen3-1.7B-GGUF` *(iPhone)* | Dense | 1.7B / 1.7B | GGUF `Q4_K_M` | 1.194 GiB (`1,282,439,264` B) | MacBook M2, iPhone 15 |
| `SmolLM2-1.7B-Instruct` | `HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF` | Dense | 1.7B / 1.7B | GGUF `Q4_K_M` | *`0` in JSON metadata*‡ | iPhone 15 |
| `Qwen3-4B` | `Qwen/Qwen3-4B-GGUF` | Dense | 4.0B / 4.0B | GGUF `Q4_K_M` | 2.326 GiB (`2,497,280,256` B) | MacBook M2, iPhone 15 |
| `OLMoE-1B-7B-0125-Instruct` | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` | **MoE** | 6.9B / 1.3B | GGUF `Q4_K_M` | 3.924 GiB (`4,213,512,192` B) | MacBook M2 |
| `Qwen3-8B` (GGUF) | `Qwen/Qwen3-8B-GGUF` | Dense | 8.2B / 8.2B | GGUF `Q4_K_M` | 4.682 GiB (`5,027,783,488` B) | Linux RTX 5070, MacBook M2 |
| `Qwen3-8B` (HF) | `Qwen/Qwen3-8B` | Dense | 8.2B / 8.2B | Safetensors `BF16` | 15.256 GiB (`16,381,516,776` B) | Linux RTX 5070 |
| `Qwen3-14B` | `Qwen/Qwen3-14B-GGUF` | Dense | 14.8B / 14.8B | GGUF `Q4_K_M` | 8.384 GiB (`9,001,752,960` B) | Linux RTX 5070 |
| `Qwen3-30B-A3B` | `Qwen/Qwen3-30B-A3B-GGUF` | **MoE** | 30.5B / 3.3B | GGUF `Q4_K_M` | 17.282 GiB (`18,556,685,824` B) | Linux RTX 5070 |
| `Qwen3-32B` | `Qwen/Qwen3-32B-GGUF` | Dense | 32.8B / 32.8B | GGUF `Q4_K_M` | 18.405 GiB (`19,762,149,024` B) | Linux RTX 5070 |

*‡Metadata note: `SmolLM2-1.7B-Instruct-Q4_K_M.gguf` was left at template default `file_size_bytes: 0` in `iphone15-results.json` (valid under Schema v1.0, which allows `>= 0`). `Qwen3-1.7B-Q4_K_M.gguf` has identical `1,282,439,264` byte size across both iPhone 15 and MacBook M2 despite differing mirror repo IDs (`Qwen/` vs `ggml-org/`).*

---

## 3. Offload Technique Taxonomy, Mechanics & Search Architecture

### 3.1 Verified Offload Techniques (Primary Sources)

All flags and APIs below were verified directly against official primary documentation (see `working/research/offload-taxonomy-v1.md` and Section 9 References):

| Stack | Technique | Verified Flag / API | Mechanism & Primary Source |
|---|---|---|---|
| **`llama.cpp`** | **Partial GPU layer offload** | `-ngl N` / `all` / `0` | Places `N` transformer layers in GPU VRAM and remaining layers in host RAM (`ggml-org/llama.cpp` `tools/cli/README.md`). |
| **`llama.cpp`** | **Dense FFN CPU offload** | `-ngl all -ncffn N` | Keeps attention projections on GPU while routing dense FFN weights of the first `N` layers to CPU RAM (`tools/cli/README.md`). |
| **`llama.cpp`** | **MoE expert CPU offload** | `-cmoe` / `-ngl all -ncmoe N` | Keeps shared attention + router tensors on GPU while placing all (`-cmoe`) or the first `N` layers' MoE experts (`-ncmoe N`) in CPU RAM (`tools/cli/README.md`). |
| **`llama.cpp`** | **MoE GPU expert cache** | `-cmoe --moe-cache-mib M` | Allocates an `M` MiB GPU LRU cache for hot experts stored in CPU RAM (`tools/cli/README.md`). |
| **`llama.cpp`** | **Built-in auto memory fit** | `-fit on\|off` (default `on`) | Automatically adjusts unset `-ngl`/`-c` to fit free device memory (`tools/cli/README.md`). **Important:** OffloadOptimiser passes `-fit off` during controlled sweeps and benchmarks `-fit on` explicitly as the heuristic baseline. |
| **`llama.cpp`** | **KV cache quantization & FA** | `-ctk TYPE -ctv TYPE`, `-fa on\|off` | Quantizes K/V cache (`f16`, `q8_0`, `q4_0`); quantized V cache requires Flash Attention `-fa on` (verified empirically: all 7 `error` runs across Linux/MacBook occurred when combining `q8_0`/`q4_0` KV with `-fa off`). |
| **`llama.cpp`** | **Load mode & micro-batch** | `-lm mmap\|none\|mlock`, `-ub N`, `-t N` | Controls memory-mapping vs. direct read/pinning (`-lm`), prefill scratch buffer size (`-ub`), and CPU worker threads (`-t`). |
| **`PyTorch / HF`** | **`accelerate` GPU+CPU / Disk** | `device_map="auto"`, `max_memory`, `offload_folder` | Builds an empty skeleton (`init_empty_weights`) and attaches forward hooks streaming CPU or disk-mapped weights to GPU per layer (`huggingface/accelerate` `big_modeling.md`, `big_modeling.py`). |
| **`PyTorch / HF`** | **`bitsandbytes` 4-bit / 8-bit** | `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)` | Quantizes weights on load to 4-bit NF4 (with double quant) or `LLM.int8()` 8-bit; `llm_int8_enable_fp32_cpu_offload=True` dispatches overflow modules to CPU in **FP32**, increasing host RAM (`huggingface/transformers` `bitsandbytes.md`). |
| **`PyTorch / HF`** | **KV cache offload / FP8** | `cache_implementation="offloaded"` or `"quantized"` (`backend="fp8"`) | Offloads inactive layers' KV cache to CPU or quantizes KV to `float8_e4m3fn` (`huggingface/transformers` `kv_cache.md`). |
| **`PyTorch / HF`** | **AirLLM layer streaming** | `AutoModel.from_pretrained(..., compression="4bit")` | Splits checkpoints into per-layer disk shards and streams one layer at a time to GPU (`lyogavin/airllm` `README.md`). |
| **iOS Mobile** | **Metal GGUF + entitlements** | PocketPal AI (`llama.rn`, `n_gpu_layers`, `cache_type_k/v`) | Uses `increased-memory-limit` & `extended-virtual-addressing` entitlements (`a-ghorbani/pocketpal-ai` PR #651, `mybigday/llama.rn` README) to raise the iOS Jetsam ceiling above default foreground limits. |

### 3.2 OffloadOptimiser 4-Stage Pruned Search & Measurement Protocol

Rather than brute-forcing a 1,000+ trial Cartesian product, OffloadOptimiser executes a deterministic 4-stage pipeline (`working/code/src/offload_optimiser/optimizer.py`):
- **Stage 0 (Hardware & Model Probe):** Detects GPU VRAM, RAM, CPU topology, and available CLI flags (`--help` introspection); parses GGUF headers (`n_layers`, `n_experts`, KV head dims) or HF `config.json`.
- **Stage 1 (Anchor Baselines):** Benchmarks default `-fit on` and CPU-only (`-ngl 0`, or `mmap_lazy_disk` on unified-memory macOS) using short `128/32` probes (1 warmup + 1 timed rep, 60 s timeout).
- **Stage 2 (Binary Search with Monotonic OOM Pruning):** Binary-searches max non-OOM `-ngl` and min `-ncffn` (dense) or min `-ncmoe` (MoE), plus `-cmoe` and `--moe-cache-mib` (`25% / 50% / 75%` free VRAM). Any OOM prunes more aggressive placements automatically.
- **Stage 3 (Local Coordinate Refinement on Top-2 Candidates):** Re-verifies the top-2 layouts at full workload (`ctx=4096`, `n_prompt=512`, `n_gen=128`, greedy `temp=0.0`, `seed=42`, `--reasoning off`, 1 warmup + 3 timed reps, 300 s timeout), sweeping KV cache (`f16 → q8_0 → q4_0`, plus **KV-promotion probes** to check if smaller KV allows 1–2 extra GPU layers!), Flash Attention (`on`/`off`), load mode (`mmap`/`none`/`mlock`), threads (`4`/`8`/`16`), and micro-batch (`128`/`256`/`512`/`1024`).
- **Stage 4 (Pareto Selection):** Emits crash-safe Schema v1.0 JSONL and extracts the non-dominated frontier across Decode (`tg_tps_mean`), Prefill/TTFT (`pp_tps_mean`, `ttft_ms_mean`), and Peak Memory (`peak_vram_mb` on discrete GPUs, `peak_rss_mb` on unified memory).

---

## 4. Device Analysis: Linux PC (RTX 5070 12 GB + 32 GB RAM)

Across 5 models (4 GGUF via `llama.cpp`, 1 BF16 safetensors via `PyTorch/HF`), OffloadOptimiser executed **137 total trials** (`116 ok`, `18 oom_vram`, `3 error`). All runs executed on AC power under `ctx=4096`. Because this is a desktop Linux workstation with a running display server, total GPU VRAM includes a **~1.0–1.4 GiB desktop compositor baseline** (`1,033 MiB` used at idle profile; `1,000–1,400 MiB` difference between `peak_vram_mb` and `peak_vram_process_mb`). Both total and process-only VRAM are logged in JSONL and reported below.

![Linux RTX 5070 Baseline vs Best Decode](charts/v1/chart-01-rtx5070-speedup-v1.png)

### 4.1 Fits-in-VRAM Reference Models (`Qwen3-8B` GGUF & `Qwen3-14B` GGUF)

Both `Qwen3-8B-Q4_K_M` (4.68 GiB) and `Qwen3-14B-Q4_K_M` (8.38 GiB) fit completely inside the RTX 5070's 12,227 MiB VRAM at `ctx=4096` (`0` OOMs across 48 combined trials):
- **`Qwen3-8B` GGUF (24/24 ok):** `llamacpp_auto_fit` with `-lm mlock -ub 128` peaked at **106.49 ± 0.27 tok/s** decode (`6,498 MiB` total / `5,306 MiB` process VRAM, `923 MiB` RSS), edging out default `mmap` (`105.59 tok/s`, `5,258 MiB` RSS) while reducing host RSS by **4.2 GiB** (because `-lm none`/`mlock` frees the host mmap page cache after CUDA upload). Fastest prefill reached **4,264.42 tok/s** (`136.52 ms` TTFT) with `-fit off -ngl all -ub 512`. Disabling Flash Attention (`-fa off`) dropped decode to `99.99–100.06 tok/s` and slashed prefill by **31%** (`2,896–2,959 tok/s`). Pure CPU (`-ngl 0`) measured **11.84 tok/s** (`9.0×` slower than GPU).
- **`Qwen3-14B` GGUF (24/24 ok):** Switching load mode from default `mmap` (`61.98 tok/s`, `2,469.24 tok/s` prefill, `9,047 MiB` RSS) to **`-lm mlock`** (`-fit on -lm mlock`) boosted both decode to **66.69 ± 0.02 tok/s (`+7.6%`)** and prefill to **2,675.21 tok/s (`217.60 ms` TTFT)** while dropping host RSS from `9,047 MiB` to `1,032 MiB` (`10,529 MiB` total / `9,342 MiB` process VRAM). Quantizing KV to `q4_0` saved `456 MiB` process VRAM (`9,342 → 8,886 MiB`) at a minor `-1.6%` decode cost (`60.97 tok/s`).

### 4.2 Oversized Models Past the 12 GB VRAM Wall (`Qwen3-30B-A3B` MoE vs. `Qwen3-32B` Dense)

![RTX 5070 Decode vs Peak VRAM Pareto Frontiers](charts/v1/chart-02-rtx5070-pareto-v1.png)

#### `Qwen3-30B-A3B` MoE (17.28 GiB Q4_K_M — 36 runs: 29 ok, 6 `oom_vram`, 1 `error`)

| Strategy / Trial | Key Flags | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Total VRAM (Proc) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `cpu_only` (3-rep) | `-ngl 0 -t 8` | 23.79 ± 0.17 | 501.65 | 1,122.48 | 1,818 (848) | 18,801 |
| `moe_all_cpu` (1-rep probe) | `-ngl all -cmoe` | 42.04 | 238.15 | 594.85 | 2,821 (1,772) | 18,259 |
| `moe_cpu_gpu_cache` (1-rep, 2/4/6 GiB) | `-cmoe --moe-cache-mib 2095/4191/6286` | 30.85 / 46.46 / 58.08 | 265–271 | 522–545 | 4,915 / 7,013 / 9,103 | 18,256 |
| `llamacpp_auto_fit` (1-rep probe) | `-fit on` | 68.73 | 400.86 | 353.82 | 10,839 (9,766) | 18,255 |
| `moe_partial_cpu` (3-rep base) | `-ngl all -ncmoe 23 -ctk f16` | 73.40 ± 0.42 | 1,069.53 | 520.49 | 11,611 (10,558) | 18,159 |
| **Fastest Decode** (`r2-kv-promo-ncmoe22`) | `-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0 -t 8` | **76.04 ± 0.05** | 1,097.30 | 507.11 | **11,672 (10,610)** | 18,159 |
| **Fastest Prefill / TTFT** (`r2-lm-none`) | `-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0 -lm none` | 73.61 ± 1.59 | **1,463.61** | **384.90** | 11,688 (10,610) | **8,656** |
| SMT oversubscription check (`r2-t16`) | `-ngl all -ncmoe 22 -ctk q4_0 -t 16` | 53.28 ± 1.51 | 1,020.72 | 549.86 | 11,558 (10,610) | 18,159 |

- **Verified binary-search & KV-promotion behavior:** With `f16` KV cache, `-ncmoe 22` hit a CUDA OOM (`failed to allocate CUDA0 buffer`) while `-ncmoe 23` passed (`73.40 tok/s`). During Stage-3 refinement on `-ncmoe 24`, switching KV to `q4_0` freed enough VRAM for OffloadOptimiser's automatic KV-promotion probe to re-test `-ncmoe 22`, which succeeded cleanly at **76.04 tok/s** (`10,610 MiB` process VRAM, zero swap)!
- **Static `-ncmoe` vs. dynamic `--moe-cache-mib` (empirical observation):** Allocating `6,286 MiB` to `--moe-cache-mib` (`9,103 MiB` total VRAM) achieved `58.08 tok/s`—slower than static `-ncmoe 24` (`70.60 tok/s`) and `-ncmoe 22` (`76.04 tok/s`), and at `2,095 MiB` cache (`30.85 tok/s`) cache-miss upload overhead actually ran slower than pure `-cmoe` without GPU caching (`42.04 tok/s` at `2,821 MiB` VRAM). *Engineering interpretation:* When host CPU memory bandwidth (Ryzen 7 7800X3D DDR5) is fast and 3.3B active parameters are sparse, keeping entire expert layers permanently resident in VRAM (`-ncmoe`) avoids per-token PCIe cache thrashing.
- **Exact reproducible command (Fastest Decode — 76.04 tok/s):**
  ```bash
  llama-completion -m working/benchmarks/models/Qwen3-30B-A3B-Q4_K_M.gguf \
    -fit off -ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0 -fa on -lm mmap \
    -c 4096 -b 2048 -ub 512 -t 8 -n 128 --temp 0.00 --top-k 1 -s 42 --reasoning off
  ```

#### `Qwen3-32B` Dense (18.40 GiB Q4_K_M — 41 runs: 28 ok, 11 `oom_vram`, 2 `error`)

| Strategy / Trial | Key Flags | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Total VRAM (Proc) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `cpu_only` (1-rep probe) | `-ngl 0 -t 8` | 2.89 | 126.81 | 1,418.62 | 2,297 (1,134) | 20,450 |
| `dense_hybrid_ncffn` (1-rep max) | `-ngl all -ncffn 42 -ctk f16` | 5.15 | 218.88 | 815.64 | 11,616 (10,506) | 19,309 |
| `llamacpp_auto_fit` (3-rep verify) | `-fit on -ctk f16 -t 8` | 5.08 ± 0.06 | 340.51 | 1,788.41 | 11,291 (9,702) | 19,315 |
| `dense_partial_ngl` (3-rep `r1-kv-q4_0`) | `-ngl 33 -ctk q4_0 -ctv q4_0 -t 8` | 5.50 ± 0.01 | 378.14 | 1,615.13 | 11,270 (10,206) | 19,309 |
| **Fastest Prefill / TTFT** (`r1-ub1024`) | `-ngl 33 -ctk q4_0 -ctv q4_0 -ub 1024 -t 8` | 5.38 ± 0.10 | **573.83** | **1,131.47** | 11,738 (10,540) | 19,309 |
| **Fastest Decode** (`r2-t4`) | `-ngl 34 -ctk q4_0 -ctv q4_0 -t 4` | **5.54 ± 0.08** | 302.48 | 1,972.83 | **11,619 (10,506)** | 19,309 |
| SMT oversubscription check (`r1-t16`) | `-ngl 33 -ctk q4_0 -ctv q4_0 -t 16` | 3.84 ± 0.42 | 347.50 | 1,824.46 | 11,409 (10,206) | 19,309 |

- **`-ngl` beats `-ncffn` on dense 32B:** Keeping full layers contiguously on GPU (`-ngl 33` at `5.42` probe / `5.50` 3-rep, promoted via `q4_0` KV to `-ngl 34` at **5.54 tok/s**) outperformed offloading dense FFN matrices (`-ncffn 42` max `5.15 tok/s`; `-ncffn 41` OOM'd) because dense FFN weights dominate per-token bytes read on every single layer, causing GPU↔CPU synchronization at every layer under `-ncffn`.
- **OOM cliff mapped cleanly:** Binary search logged 11 genuine CUDA OOMs (`-ngl all/49/41/37/35/34` with `f16` KV, `-ncffn 32/40/41`, `-ngl 35` with `q4_0` KV, and `-ub 1024` at `-ngl 34`) without crashing the harness.
- **Exact reproducible command (Fastest Decode — 5.54 tok/s):**
  ```bash
  llama-completion -m working/benchmarks/models/Qwen3-32B-Q4_K_M.gguf \
    -fit off -ngl 34 -ctk q4_0 -ctv q4_0 -fa on -lm mmap \
    -c 4096 -b 2048 -ub 512 -t 4 -n 128 --temp 0.00 --top-k 1 -s 42 --reasoning off
  ```

### 4.3 PyTorch / HuggingFace Offload Strategies (`Qwen3-8B` BF16, 15.26 GiB — 12 runs: 11 ok, 1 `oom_vram`)

| Strategy | Workload | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Load (s) | Total VRAM (Proc) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`bnb_4bit` (NF4, double-quant, BF16)** | 3-rep `512/128` | **41.51 ± 0.16** | **3,130.52** | **163.63** | 5.76 | **7,735 (6,298)** | 16,791 |
| `bnb_4bit` + `quantized_fp8` KV | 3-rep `512/128` | 38.40 ± 0.06 | 3,015.88 | 169.77 | 5.61 | **7,547 (6,282)** | 16,791 |
| `bnb_4bit` + `offloaded` KV (CPU) | 3-rep `512/128` | 36.91 ± 0.20 | 3,003.89 | 170.45 | 5.49 | 7,627 (6,376) | 16,792 |
| `bnb_8bit` (GPU-only) | 1-rep `128/32` | *`oom_vram`* | — | — | — | 1,579 (164) | 1,050 |
| `bnb_8bit_cpu_offload` (+ FP8 KV) | 3-rep `512/128` | 4.40 ± 0.02 | 1,804.43 | 283.85 | 9.73 | 9,205 (7,920) | 17,516 |
| `accelerate_gpu_cpu` (`8GiB` GPU / `22GiB` CPU) | 1-rep `128/32` | 2.04 | 241.54 | 529.94 | 3.93 | 9,380 (8,158) | 13,522 |
| `accelerate_disk` (`8GiB` GPU / `3GiB` CPU / disk) | 1-rep `128/32` | 1.24 | 156.65 | 817.13 | 3.99 | 9,422 (8,158) | 7,728 |
| **`airllm` (4-bit layer streaming)** | 1-rep `128/32` | 0.28 | 36.17 | 3,538.79 | 7.16 | **3,195 (1,784)** | 7,806 |

- **Honest `PyTorch / HF` vs. `llama.cpp` trade-off:** On the exact same `Qwen3-8B` weights and RTX 5070 GPU, `llama.cpp` Q4_K_M (`106.49 tok/s`, `6,498 MiB` VRAM, `923 MiB` RSS, `0.46 s` load) is **2.57× faster** in decode, loads **12.4× faster**, and uses **1,237 MiB less VRAM** and **15.5 GiB less host RAM** than `PyTorch / HF` `bitsandbytes` 4-bit NF4 (`41.51 tok/s`, `7,735 MiB` VRAM, `16,791 MiB` RSS during safetensors loading, `5.76 s` load). *Engineering guidance:* Use `llama.cpp` GGUF whenever interactive speed and minimal RAM footprint matter; use `PyTorch/HF` `bnb_4bit` when you need direct Hugging Face safetensors compatibility, Python hooks, or fine-tuning pipelines—and reserve `AirLLM` strictly as an extreme low-VRAM fallback (`1,784 MiB` process VRAM at `0.28 tok/s`) when a model exceeds VRAM+RAM combined.

---

## 5. Device Analysis: MacBook Air M2 (8 GB Unified RAM)

Across 4 models (`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `OLMoE-1B-7B`), OffloadOptimiser executed **86 total trials** (`62 ok`, `19 timeout`, `4 error`, `1 oom_vram`) using Homebrew `llama-completion` build `13368` on macOS `27.3`. Because Apple Silicon shares one physical 8,192 MiB unified pool between CPU and Metal GPU, discrete `peak_vram_mb` is honestly recorded as `null` while `peak_rss_mb` and `swap_used_delta_mb` track true unified memory pressure.

![MacBook Air M2 8 GB Unified RAM Analysis](charts/v1/chart-03-macbook-m2-8gb-v1.png)

### 5.1 Run Conditions, Power States & `Qwen3-8B` Early Stop (Methodological Disclosure)

Per `working/benchmarks/raw/macbook-m2-8gb-session.log` (and audited in `011`):
- **`Qwen3-1.7B` (20 runs: 17 ok, 1 timeout, 2 error):** Ran entirely on **battery power** (23% → 20%).
- **`Qwen3-4B` (20 runs: 19 ok, 1 error):** Started on **battery power** (20%, so JSONL `device.power_state` records `"battery"`) and was plugged into **AC power** mid-run (ending at 29% charging).
- **`Qwen3-8B` (22 runs: 3 ok, 18 timeout, 1 `oom_vram`):** Ran entirely on **battery power** (73% start) and stopped cleanly after trial #22 (`r1-ub256`, ~2 hours runtime), after logging 18 swap timeouts, 1 genuine Metal OOM (`kIOGPUCommandBufferCallbackErrorOutOfMemory` on `-ngl all`), and 3 `ok` runs—including the full 3-rep `512/128` verification win (`r1-ub128`, `2.01 tok/s`). Trials `r1-ub1024` and `r2-*` were omitted because the battery run was stopped after `r1-ub256` timed out.
- **`OLMoE-1B-7B` (24 runs: 23 ok, 1 error):** Ran entirely on **AC power** (32% → 48% charging).
- **All 4 `error` records** (`1.7B` #6 & #14, `4B` #14, `OLMoE` #10) were genuine `llama.cpp` context-creation rejections when pairing quantized V cache (`q8_0`/`q4_0`) with `-fa off`; both `-fa off` trials with `f16` KV cache succeeded.

### 5.2 Model-by-Model MacBook Air M2 Results

| Model | Strategy / Trial | Key Flags | Decode (tok/s) | Prefill (tok/s) | TTFT (ms) | Peak RSS (MiB) | Swap Delta (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| **`Qwen3-1.7B`** | `llamacpp_auto_fit` (1-rep / 3-rep) | `-fit on -ctk f16` | 14.96† / 19.09 | 140.5 / 282.6 | 1,035 / 1,973 | 1,823 / 1,835 | 0 |
| **`Qwen3-1.7B`** | **Fastest Decode** (`r1-ub256`) | `-fit off -ngl all -ctk q8_0 -ctv q8_0 -ub 256` | **24.15 ± 0.88** | 301.01 | 1,852.32 | 1,622 | 0 |
| **`Qwen3-1.7B`** | Fastest Prefill (`r1-ub1024`) | `-fit off -ngl all -ctk q8_0 -ctv q8_0 -ub 1024` | 21.78 ± 2.98 | **323.29** | **1,734.93** | 1,623 | +4 |
| **`Qwen3-4B`** | `llamacpp_auto_fit` (1-rep / 3-rep) | `-fit on -ctk f16` | 8.92† / 5.89 | 93.3 / 66.3 | 1,570 / 8,394 | 3,103 / 3,098 | +60 / +188 |
| **`Qwen3-4B`** | **Fastest Decode** (`r1-verify-base`) | `-fit off -ngl all -ctk f16 -ctv f16 -ub 512` | **11.91 ± 0.19** | 142.49 | 3,889.60 | 3,123 | 0 |
| **`Qwen3-4B`** | **Fastest Prefill + Low RSS** (`r1-kv-q4_0`) | `-fit off -ngl all -ctk q4_0 -ctv q4_0 -ub 512` | 11.72 ± 0.10 | **145.36** | **3,814.30** | **2,714** | 0 |
| **`Qwen3-8B`** | `llamacpp_auto_fit` (1-rep probe) | `-fit on -ctk f16 -ub 512` | 0.20† | 33.48 | 9,000.77 | 4,654 | +524 |
| **`Qwen3-8B`** | `dense_full_gpu` (`-ngl all`) | `-fit off -ngl all` | *`oom_vram`* | — | — | 4,177 | +279 |
| **`Qwen3-8B`** | **Rescued 3-Rep Winner** (`r1-ub128`) | `-fit off -ngl 2 -ctk f16 -ctv f16 -ub 128` | **2.01 ± 0.89** *(1.74, 1.29, 3.01)* | 13.52 | 40,687.15 | 4,888 | +1,067 |
| **`OLMoE-1B-7B`** | `llamacpp_auto_fit` (1-rep probe) | `-fit on -ctk f16 -ub 512` | 5.00† | 161.17 | 1,105.76 | 4,531 | +96 |
| **`OLMoE-1B-7B`** | `moe_partial_cpu` (`-ncmoe 1 -t 8`) | `-fit off -ngl all -ncmoe 1 -t 8` | 7.02 ± 0.12 | 201.63 | 3,088.05 | 4,532 | +243 |
| **`OLMoE-1B-7B`** | `moe_partial_cpu` (`-ncmoe 1 -t 4`) | `-fit off -ngl all -ncmoe 1 -t 4` | **22.16 ± 0.61** *(3.16× vs -t 8)* | 192.80 | 3,075.05 | 4,534 | +128 |
| **`OLMoE-1B-7B`** | Lowest RSS (`r2-kv-q4_0`) | `-fit off -ngl all -ncmoe 1 -ctk q4_0 -ctv q4_0` | 6.47 ± 0.99 | 213.49 | 2,894.55 | **3,987** | +139 |
| **`OLMoE-1B-7B`** | **Fastest Decode** (`r1-ub256`) | `-fit off -ngl all -ctk q8_0 -ctv q8_0 -lm none -ub 256` | **30.46 ± 4.36** | 399.04 | 1,511.19 | 4,316 | +156 |
| **`OLMoE-1B-7B`** | **Fastest Prefill / TTFT** (`r1-ub1024`) | `-fit off -ngl all -ctk q8_0 -ctv q8_0 -lm none -ub 1024` | 30.44 ± 3.63 | **510.67** | **1,178.30** | 4,323 | +52 |

### 5.3 Key Unified-Memory Insights on Apple M2 (8 GB)

1. **Why `OLMoE-1B-7B` jumped 6.1× over `-fit on`:** Under default `-fit on`, `llama.cpp` conservatively offloaded part of the 3.92 GiB model to CPU (`5.00 tok/s`). Disabling `-fit` and running `-ngl all` (no `-ncmoe` flag) with `-ctk q8_0 -ctv q8_0 -lm none -ub 256` kept all experts on Metal (`4,316 MiB` RSS) and hit **30.46 tok/s** decode (**30.44 tok/s** and **510.67 tok/s** prefill at `-ub 1024`).
2. **Apple M2 P-core thread scaling (`3.16×` gain):** With just 1 MoE layer on CPU (`-ncmoe 1`), running `-t 8` scheduled threads across all 4 Performance + 4 Efficiency cores (`7.02 tok/s`). Pinning to **`-t 4`** (matching the 4 P-cores) jumped throughput to **22.16 tok/s**—confirming that E-cores act as synchronization stragglers in hybrid Metal+CPU inference.
3. **KV-cache quantization as a unified-memory lever:** Quantizing KV from `f16 → q4_0` trimmed Peak RSS by **409 MiB** on `Qwen3-4B` (`3,123 → 2,714 MiB` with `0` swap and actually *faster* prefill: `145.36` vs `142.49 tok/s`), **334 MiB** on `OLMoE-1B-7B` Full GPU (`4,579 → 4,245 MiB`), and **544 MiB** on `OLMoE-1B-7B -ncmoe 1` (`4,532 → 3,987 MiB`).
4. **The 8 GB hard ceiling (`Qwen3-8B`, 4.68 GiB):** Attempting `-ngl all` immediately hit a real Metal allocation failure (`kIOGPUCommandBufferCallbackErrorOutOfMemory`), and `-ngl 3..18` plus every `-ncffn` trial timed out in macOS swap thrashing (`+400` to `+1,508 MiB` swap). Only `-ngl 2` with reduced prefill scratch **`-ub 128`** completed the full 3-rep verification (`2.01 tok/s`, **10.1×** faster than `-fit on`'s `0.20 tok/s`, though still non-interactive at `40.7 s` TTFT). *Engineering recommendation:* On an 8 GB MacBook Air, stay at `<= 4 GiB` checkpoints (`Qwen3-4B` dense or `OLMoE-1B-7B` MoE) for interactive daily use.
5. **Exact reproducible command (`OLMoE-1B-7B` Fastest Decode — 30.46 tok/s):**
   ```bash
   llama-completion -m working/benchmarks/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf \
     -fit off -ngl all -ctk q8_0 -ctv q8_0 -fa on -lm none \
     -c 4096 -b 2048 -ub 256 -t 8 -n 128 --temp 0.00 --top-k 1 -s 42 --ignore-eos
   ```
   *(Note: per recorded `config.command`, `moe_full_gpu` uses `-ngl all` directly with no `-ncmoe 0` flag.)*

---

## 6. Device Analysis: iPhone 15 (6 GB RAM, Apple A16 Bionic)

Mobile measurements were captured directly on a physical **iPhone 15 (6 GB RAM, Apple A16 Bionic, iOS 27.3.1)** on battery using **PocketPal AI `v1.25.1 (163)`** (`llama.cpp`/`llama.rn` Metal backend) with `n_prompt=64`, `n_gen=128`, `temperature=0.0`, `mmap=true`, and imported into Schema v1.0 JSONL via `offload-opt import-mobile`. Two optional stress runs in `iphone15-results.json` (`Qwen3-4B mmap=false` and `OLMoE-1B-7B` extreme test) were not executed and are honestly marked `"skip"`.

![iPhone 15 PocketPal AI Decode and Cold vs Warm TTFT](charts/v1/chart-04-iphone15-mobile-v1.png)

### 6.1 Complete iPhone 15 Results (With Cold Rep-1 vs. Mean TTFT)

| Model | Strategy & PocketPal Config | Reps | Decode (tok/s) | Cold Rep-1 TTFT (ms) | Mean TTFT (ms) | Per-Rep TTFT Samples (ms) |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3-1.7B`** (1.19 GiB) | `mobile_cpu_only` (`ngl=0`, `f16` KV, `ctx 2048`) | 3 | 24.46 ± 1.37 | **1,131** | 420.0* | `[1131, 65, 64]` |
| **`Qwen3-1.7B`** (1.19 GiB) | `mobile_metal_gguf` (`ngl=99`, `f16` KV, `ctx 2048`) | 3 | 34.92 ± 1.23 | **469** | 278.0* | `[469, 82, 283]` |
| **`Qwen3-1.7B`** (1.19 GiB) | **`mobile_metal_kv_q8`** (`ngl=99`, `q8_0` KV, `ctx 2048`) | 3 | **35.09 ± 1.43** | **315** | 139.0* | `[315, 52, 50]` |
| **`SmolLM2-1.7B`**‡ | `mobile_metal_gguf` (`ngl=99`, `f16` KV, `ctx 2048`) | **1**† | **34.20** | **310** | 310.0 | `[310]` |
| **`Qwen3-4B`** (2.33 GiB) | `mobile_metal_gguf` (`ngl=99`, `f16` KV, `ctx 2048`) | **1**† | 14.45 | **679** | 679.0 | `[679]` |
| **`Qwen3-4B`** (2.33 GiB) | **`mobile_metal_ctx1024_kv_q4`** (`ngl=99`, `q4_0` KV, `ctx 1024`) | **1**† | **14.99** | **685** | 685.0 | `[685]` |

*Methodological notes:*
- *\*PocketPal AI prompt/KV-cache reuse:* On all three 3-rep `Qwen3-1.7B` runs, Rep 1 represents true **cold prompt evaluation** (`1,131 ms` CPU, `469 ms` Metal `f16`, `315 ms` Metal `q8_0`), whereas Reps 2–3 reuse cached prompt prefix state (`65/64 ms`, `82/283 ms`, `52/50 ms`). Consequently, the `139 ms` vs. `278 ms` mean TTFT gap reflects **both** faster cold evaluation (`315` vs `469 ms`) **and** cache reuse on Rep 3 (`50` vs `283 ms`)—it must **not** be attributed solely to `q8_0` KV quantization.
- *†Single-rep runs (`repetitions: 1`):* `SmolLM2-1.7B` and both `Qwen3-4B` runs had 1 timed repetition after warmup (no multi-rep stddev).
- *‡Metadata note:* `SmolLM2-1.7B-Instruct-Q4_K_M.gguf` carries `file_size_bytes: 0` in the recorded JSON; iOS does not expose per-process RSS or prefill tok/s inside PocketPal AI (`peak_rss_mb` and `pp_tps_mean` are honestly `null`).

### 6.2 Key Mobile Insights

1. **Metal GPU delivers a 1.43× decode speedup and 2.4×–3.6× faster cold TTFT on A16 Bionic:** Enabling Metal (`ngl=99`) raised `Qwen3-1.7B` decode from `24.46 tok/s` (CPU-only) to `34.92–35.09 tok/s` and cut cold Rep-1 TTFT from `1,131 ms` down to `315–469 ms`.
2. **A 4B `Q4_K_M` model (2.33 GiB) survives 6 GB iOS Jetsam at interactive speed:** Thanks to PocketPal AI's `increased-memory-limit` entitlement (verified in PR #651) and `mmap=true`, `Qwen3-4B` loaded and decoded cleanly at **14.45 tok/s** (`ctx=2048, f16 KV`) and **14.99 tok/s** (`ctx=1024, q4_0 KV`) without triggering a Jetsam kill.
3. **Interesting cross-device comparison (`Qwen3-1.7B` & `Qwen3-4B`):** On short prompts (`n_prompt=64, ctx=2048`), the iPhone 15 A16 Bionic decoded `Qwen3-1.7B` at `35.09 tok/s` and `Qwen3-4B` at `14.99 tok/s`—faster than the fanless MacBook Air M2 at `ctx=4096, n_prompt=512` (`24.15` and `11.91 tok/s`, respectively). *Caveat:* These are **not** identical workloads (`ctx=2048, n_prompt=64` on iPhone vs. `ctx=4096, n_prompt=512` on battery-powered MacBook Air M2), so differences reflect both KV context length and power/thermal state rather than raw hardware bandwidth alone.

---

## 7. Practical Decision Matrix (Engineering Recommendations)

*Note: Recommendations below synthesize our verified 229-run empirical results into actionable defaults. Always run `offload-opt optimize` on your specific host to confirm exact layer counts and memory margins.*

| Your Hardware & Constraint | Model Architecture | Recommended Stack & Strategy | Key Flags to Try First | Expected Behavior (From Our Runs) |
|---|---|---|---|---|
| **Discrete GPU (8–16 GB VRAM), model fits VRAM** | Dense (`8B–14B Q4_K_M`) | `llama.cpp` full GPU | `-fit on -fa on -lm mlock` (or `-lm none`) | Full GPU bandwidth (`66.7–106.5 tok/s` on RTX 5070); `-lm mlock`/`none` drops host RSS by 4–8 GiB and boosts 14B by `+7.6%`. |
| **Discrete GPU (8–16 GB VRAM), model > VRAM, fits RAM** | **MoE** (`30B-A3B Q4_K_M`) | `llama.cpp` partial MoE CPU offload | `-fit off -ngl all -ncmoe N -ctk q4_0 -ctv q4_0 -fa on -t <phys_cores>` | **Interactive speed (`76.04 tok/s`)!** Use binary search for min `-ncmoe N`; avoid SMT oversubscription (`-t 16` lost `-30%`); prefer `-ncmoe` over `--moe-cache-mib`. |
| **Discrete GPU (8–16 GB VRAM), model > VRAM, fits RAM** | Dense (`32B Q4_K_M`) | `llama.cpp` partial layer offload | `-fit off -ngl N -ctk q4_0 -ctv q4_0 -fa on -t <phys_or_half>` | Bandwidth-limited (`5.54 tok/s` on RTX 5070). Prefer `-ngl` over `-ncffn`; `q4_0` KV buys +1–2 extra GPU layers; raise `-ub 1024` only if VRAM permits and TTFT matters most. |
| **Discrete GPU (12 GB VRAM), PyTorch/HF safetensors > VRAM** | Dense (`8B BF16`) | `PyTorch / HF` + `bitsandbytes` 4-bit | `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=bfloat16)` | `41.51 tok/s` (`20.3×` faster than `accelerate` GPU+CPU `2.04 tok/s`, `148×` faster than `AirLLM` `0.28 tok/s`). Use `AirLLM` only if model exceeds VRAM + RAM combined. |
| **Apple Silicon Unified RAM (8 GB)** | **MoE** (`<= 4 GiB`, e.g. `OLMoE-1B-7B`) or Dense (`<= 2.5 GiB`) | `llama.cpp` Metal full GPU | `-fit off -ngl all -ctk q8_0 -ctv q8_0 -fa on -ub 256` (+ `-lm none` for MoE) | `11.9–30.5 tok/s` (`1.3×–6.1×` over `-fit on`). If using partial CPU (`-ncmoe >= 1`), **always set `-t <P-cores>`** (`-t 4` gave `3.16×` over `-t 8` on M2). |
| **Apple Silicon Unified RAM (8 GB), oversized Dense (`4.7+ GiB`)** | Dense (`8B Q4_K_M`) | Emergency fallback only | `-fit off -ngl 2 -ub 128` (or use smaller quant/model) | Rescued `0.20 → 2.01 tok/s` (`10.1×`), but incurs `+1.07 GiB` swap and `40.7 s` TTFT. Prefer `4B` dense or `OLMoE-1B-7B` instead. |
| **Mobile SoC (6 GB iOS, Jetsam limit)** | Dense (`1.7B–4B Q4_K_M`) | PocketPal AI (`llama.cpp` Metal) | `n_gpu_layers=99`, `mmap=true`, `q8_0` KV (`1.7B`, `ctx 2048`) or `q4_0` KV (`4B`, `ctx 1024`) | `34–35 tok/s` on 1.7B (`1.43×` over CPU); `14.5–15.0 tok/s` on 4B while surviving 6 GB Jetsam. |

---

## 8. Reproducibility Guide

All benchmarks, analyses, and charts in this repository are reproducible from checked-in code and raw JSONL logs:

```bash
# 1. Install OffloadOptimiser in a virtual environment (core CLI has zero required deps; psutil recommended)
python3 -m venv .venv && source .venv/bin/activate
pip install -e "working/code[telemetry]"

# 2. Profile your machine (CPU, GPU VRAM, RAM, swap, llama.cpp & Python backends)
offload-opt profile

# 3. Inspect a GGUF or HuggingFace model before running
offload-opt probe-model working/benchmarks/models/Qwen3-30B-A3B-Q4_K_M.gguf

# 4. Run 4-stage pruned optimization on any GGUF or HF model (crash-safe JSONL logging)
offload-opt optimize \
  --model working/benchmarks/models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --backend llama.cpp \
  --ctx-size 4096 --n-prompt 512 --n-gen 128 --repetitions 3 \
  --output my-run.jsonl

# 5. Reproduce full Linux PC or MacBook Air M2 benchmark suites
bash working/benchmarks/run-linux-rtx5070.sh
bash working/benchmarks/run-macbook-m2-8gb.sh

# 6. Import manual mobile/iPhone PocketPal AI JSON into Schema v1.0 JSONL
offload-opt import-mobile \
  --from-json working/benchmarks/iphone15-results.json \
  --output working/benchmarks/raw/iphone-15-pocketpal.jsonl --replace

# 7. Recompute multi-device Pareto tables from all 229 raw runs
offload-opt analyze working/benchmarks/raw/*.jsonl --format markdown

# 8. Regenerate all 5 SVG + high-DPI PNG charts directly from raw JSONL
python3 working/report/generate_charts.py
```

---

## 9. Primary Sources & References

1. **`ggml-org/llama.cpp` CLI Reference (`master`):** `tools/cli/README.md` — https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md *(verified 2026-12-22)*
2. **`ggml-org/llama.cpp` Benchmark Tool (`master`):** `tools/llama-bench/README.md` — https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md *(verified 2026-12-22)*
3. **`huggingface/accelerate` Big Model Inference:** `big_modeling.md` & `src/accelerate/big_modeling.py` — https://raw.githubusercontent.com/huggingface/accelerate/main/docs/source/usage_guides/big_modeling.md *(verified 2026-12-22)*
4. **`huggingface/transformers` `bitsandbytes` Quantization:** `docs/source/en/quantization/bitsandbytes.md` — https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/quantization/bitsandbytes.md *(verified 2026-12-22)*
5. **`huggingface/transformers` KV Cache Optimization:** `docs/source/en/kv_cache.md` — https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/kv_cache.md *(verified 2026-12-22)*
6. **`lyogavin/airllm` Layer-by-Layer Streaming:** `README.md` — https://raw.githubusercontent.com/lyogavin/airllm/main/README.md *(verified 2026-12-22)*
7. **`a-ghorbani/pocketpal-ai` iOS Memory Entitlements (PR #651, merged 2026-03-27):** https://github.com/a-ghorbani/pocketpal-ai/pull/651 *(verified 2026-12-22)*
8. **`mybigday/llama.rn` Metal & iOS Entitlements:** `README.md` — https://raw.githubusercontent.com/mybigday/llama.rn/main/README.md *(verified 2026-12-22)*
9. **`ml-explore/mlx-lm` Apple Silicon Unified Memory Reference:** `README.md` — https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md *(verified 2026-12-22)*
10. **Prior-art offload systems:** `kvcache-ai/ktransformers` (`README.md`, SOSP 2025), `SJTU-IPADS/PowerInfer` (`README.md`, `arXiv:2406.06282`), `FMInference/FlexLLMGen` (`README.md`, `arXiv:2303.06865`), `mlc-ai/mlc-llm` (`docs/deploy/ios.rst`).
