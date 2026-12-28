# OffloadOptimiser

**Automatic LLM offload benchmarking & Pareto optimization for constrained consumer hardware.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-0072B2.svg)](working/code/pyproject.toml)
[![Benchmarks: 229 Real Runs](https://img.shields.io/badge/benchmarks-229%20real%20runs-009E73.svg)](working/report/benchmark-report-v1.md)
[![Backends: llama.cpp & PyTorch/HF](https://img.shields.io/badge/backends-llama.cpp%20%7C%20PyTorch%2FHF-E69F00.svg)](working/code/src/offload_optimiser/backends/)
[![Core Dependencies: Zero](https://img.shields.io/badge/core%20deps-stdlib%20only-475569.svg)](working/code/pyproject.toml)

When an open-weight LLM exceeds your GPU's VRAM or laptop's unified RAM, default runtime heuristics (`llama.cpp -fit on`, Hugging Face `accelerate device_map="auto"`) frequently leave **1.3×–20×** of decode speed on the table—or stall in OS swap thrashing. **OffloadOptimiser** profiles your machine, probes GGUF or Hugging Face model metadata, executes a memory-pruned search across viable offload methods (`-ngl`, `-ncffn`, `-cmoe`, `-ncmoe`, `--moe-cache-mib`, KV quantization, Flash Attention, load modes, threads, micro-batching, `bitsandbytes`, `accelerate`, and `AirLLM`), and outputs the **Pareto-optimal configuration** (Fastest Decode, Fastest Prefill / TTFT, Lowest Memory) with exact reproducible commands.

---

## Cross-Device Showcase (229 Real Hardware Runs)

Every number below comes from real, reproducible measurements logged in [`working/benchmarks/raw/`](working/benchmarks/raw/) across three constrained hardware tiers: a **12 GB discrete GPU desktop** (Linux · Ryzen 7 7800X3D · RTX 5070 12 GB · 32 GB RAM), an **8 GB unified-RAM laptop** (MacBook Air M2 8 GB · macOS 27.3), and a **6 GB smartphone** (iPhone 15 · A16 Bionic · iOS 27.3.1 · PocketPal AI).

![Cross-Device Constrained-Hardware Landscape](working/report/charts/v1/chart-05-cross-device-overview-v1.png)

### Headline Results Across All 3 Hardware Tiers

| Hardware Tier | Model (Quant, Size) | Arch | Baseline (tok/s) | Best Verified (tok/s) | Speedup | Winning Offload Config | Peak Mem |
|---|---|---|---:|---:|---:|---|---|
| **RTX 5070 12 GB** | `Qwen3-8B` (Q4_K_M, 4.68 GiB) | Dense | 105.59 (`auto-fit`) | **106.49** | 1.01× | `llama.cpp` `-fit on -lm mlock -ub 128` | 6,498 MiB VRAM |
| **RTX 5070 12 GB** | `Qwen3-8B` (HF BF16, 15.26 GiB) | Dense | 2.04† (`accel GPU+CPU`) | **41.51** | **20.3×** | `PyTorch/HF` `bnb 4-bit NF4` (BF16 compute) | 7,735 MiB VRAM |
| **RTX 5070 12 GB** | `Qwen3-14B` (Q4_K_M, 8.38 GiB) | Dense | 61.98 (`auto-fit`) | **66.69** | 1.08× | `llama.cpp` `-fit on -lm mlock` | 10,529 MiB VRAM |
| **RTX 5070 12 GB** | `Qwen3-30B-A3B` (Q4_K_M, 17.28 GiB) | **MoE** | 68.73† (`auto-fit`) | **76.04** | **1.11×** *(13.7× vs 32B)* | `llama.cpp` `-ngl all -ncmoe 22 -ctk q4_0 -ctv q4_0` | 11,672 MiB VRAM |
| **RTX 5070 12 GB** | `Qwen3-32B` (Q4_K_M, 18.40 GiB) | Dense | 5.08 (`auto-fit`) | **5.54** | 1.09× | `llama.cpp` `-ngl 34 -ctk q4_0 -ctv q4_0 -t 4` | 11,619 MiB VRAM |
| **MacBook Air M2 8 GB** | `Qwen3-1.7B` (Q4_K_M, 1.19 GiB) | Dense | 14.96† *(19.09 3-rep)* | **24.15** | **1.61×** *(1.27×)* | `llama.cpp` `-ngl all -ctk q8_0 -ctv q8_0 -ub 256` | 1,622 MiB RSS |
| **MacBook Air M2 8 GB** | `Qwen3-4B` (Q4_K_M, 2.33 GiB) | Dense | 8.92† *(5.89 3-rep)* | **11.91** | **1.34×** *(2.02×)* | `llama.cpp` `-ngl all -ctk f16 -ctv f16 -ub 512` | 3,123 MiB RSS |
| **MacBook Air M2 8 GB** | `Qwen3-8B` (Q4_K_M, 4.68 GiB) | Dense | 0.20† (`auto-fit`) | **2.01** | **10.1×** | `llama.cpp` `-ngl 2 -ub 128` *(3-rep rescued)* | 4,888 MiB RSS |
| **MacBook Air M2 8 GB** | `OLMoE-1B-7B` (Q4_K_M, 3.92 GiB) | **MoE** | 5.00† (`auto-fit`) | **30.46** | **6.1×** | `llama.cpp` `-ngl all -ctk q8_0 -ctv q8_0 -lm none -ub 256` | 4,316 MiB RSS |
| **iPhone 15 6 GB** | `Qwen3-1.7B` (Q4_K_M, 1.19 GiB) | Dense | 24.46 (`CPU-only`) | **35.09** | **1.43×** | PocketPal Metal (`ngl=99, q8_0 KV, ctx 2048`) | — *(iOS)* |
| **iPhone 15 6 GB** | `SmolLM2-1.7B` (Q4_K_M)‡ | Dense | — | **34.20** *(n=1)* | — | PocketPal Metal (`ngl=99, f16 KV, ctx 2048`) | — *(iOS)* |
| **iPhone 15 6 GB** | `Qwen3-4B` (Q4_K_M, 2.33 GiB)‡ | Dense | 14.45 *(ctx 2048, n=1)* | **14.99** *(n=1)* | 1.04× | PocketPal Metal (`ngl=99, q4_0 KV, ctx 1024`) | — *(iOS)* |

*†Stage-1 1-rep `128/32` probe baseline; Stage-3 3-rep `fit-on` baselines shown in parentheses where run. ‡iPhone 15 `SmolLM2-1.7B` and `Qwen3-4B` are single-rep (`repetitions=1`) runs; `Qwen3-1.7B` cold Rep-1 TTFT is `315 ms` (Metal `q8_0`) vs. `469 ms` (Metal `f16`) vs. `1,131 ms` (CPU) — see the full report for PocketPal prompt-cache reuse details.*

### Highlight Visuals

| Desktop Discrete GPU (12 GB VRAM) | Unified-RAM Laptop (8 GB Apple Silicon) |
|---|---|
| ![RTX 5070 Speedup](working/report/charts/v1/chart-01-rtx5070-speedup-v1.png) | ![MacBook Air M2 Analysis](working/report/charts/v1/chart-03-macbook-m2-8gb-v1.png) |

- **Sparse MoE destroys the 12 GB VRAM wall:** `Qwen3-30B-A3B` (17.28 GiB) hits **76.04 tok/s** via `-ncmoe 22 + q4_0 KV`—**13.7× faster** than dense `Qwen3-32B` (**5.54 tok/s**) on the exact same RTX 5070.
- **P-core thread pinning matters massively on Apple Silicon:** On `OLMoE-1B-7B -ncmoe 1`, dropping threads from `-t 8` (4P+4E) to `-t 4` (4 P-cores only) boosted decode from **7.02 → 22.16 tok/s (3.16×)**; on Ryzen 7 7800X3D, avoiding SMT oversubscription (`-t 8` vs `-t 16`) prevented a **-30%** throughput drop on both 30B-A3B and 32B.
- **Full Technical Report (with all 5 charts, Pareto tables, OOM cliffs, and decision matrix):** [**`working/report/benchmark-report-v1.md`**](working/report/benchmark-report-v1.md)

---

## Architecture

OffloadOptimiser separates hardware introspection, backend execution, pruned search, and Pareto analysis into clean, zero-required-dependency Python modules (`working/code/src/offload_optimiser/`):

```text
┌─────────────────────────┐     ┌───────────────────────────────┐     ┌─────────────────────────────┐
│  1. Profiler & Probe    │────▶│  2. 4-Stage Pruned Optimizer  │────▶│  3. Pareto Analyzer & CLI   │
│  profiler.py            │     │  optimizer.py + monitor.py    │     │  analyzer.py + schema.py    │
│  gguf_probe.py          │     │                               │     │                             │
│  • GPU VRAM / Unified   │     │  Stage 0: Feasibility & flags │     │  • Crash-safe Schema v1.0   │
│  • RAM, Swap, CPU cores │     │  Stage 1: auto-fit & CPU base │     │    JSONL logging            │
│  • GGUF / HF config     │     │  Stage 2: Binary search +     │     │  • Non-dominated frontier:  │
│    (L, MoE, KV dims)    │     │           monotonic OOM prune │     │    1. Fastest Decode        │
│  • Backend --help scan  │     │  Stage 3: Top-2 coord descent │     │    2. Fastest Prefill/TTFT  │
└─────────────────────────┘     │           (+ KV promotion!)   │     │    3. Lowest Peak Memory    │
                                └───────────────┬───────────────┘     └─────────────────────────────┘
                                                │
                           ┌────────────────────┴────────────────────┐
                           ▼                                         ▼
              backends/llamacpp.py                      backends/pytorch_hf.py
              • -ngl, -ncffn, -cmoe, -ncmoe             • bitsandbytes 4-bit NF4 / 8-bit
              • --moe-cache-mib, -ctk/-ctv              • accelerate GPU+CPU / Disk offload
              • -fa, -lm, -t, -ub, -fit                 • transformers FP8 / offloaded KV
                                                        • AirLLM layer-by-layer streaming
```

---

## Quick Start

### 1. Install

Core CLI runs on Python `>= 3.10` with **zero required third-party dependencies** (`psutil` is recommended for accurate cross-platform RSS/swap telemetry):

```bash
python3 -m venv .venv
source .venv/bin/activate

# Minimal install (llama.cpp + telemetry)
pip install -e "working/code[telemetry]"

# Optional: add PyTorch / HuggingFace offload backends (Linux/CUDA)
pip install -e "working/code[telemetry,pytorch,bnb,airllm]"
```

### 2. Profile Hardware & Inspect a Model

```bash
# Detect CPU cores, RAM, swap, discrete/unified GPU, llama.cpp & Python libraries
offload-opt profile

# Inspect GGUF header or HF config.json (layers, MoE experts, KV cache estimate)
offload-opt probe-model path/to/Qwen3-30B-A3B-Q4_K_M.gguf
```

### 3. Auto-Optimize Any GGUF or HuggingFace Model

```bash
# Preview the pruned search plan without running inference
offload-opt optimize --model path/to/Qwen3-30B-A3B-Q4_K_M.gguf --backend llama.cpp --dry-run

# Run full 4-stage optimization with crash-safe JSONL logging
offload-opt optimize \
  --model path/to/Qwen3-30B-A3B-Q4_K_M.gguf \
  --backend llama.cpp \
  --ctx-size 4096 --n-prompt 512 --n-gen 128 --repetitions 3 \
  --output runs-30b-moe.jsonl

# Optimize a HuggingFace BF16 checkpoint on a constrained NVIDIA GPU
offload-opt optimize \
  --model path/to/Qwen3-8B-HF \
  --backend pytorch_hf \
  --include-extreme \
  --output runs-8b-hf.jsonl
```

### 4. Analyze Multi-Device JSONL & Import Mobile Runs

```bash
# Import manual PocketPal AI / mobile JSON measurements into the exact same Schema v1.0 JSONL
offload-opt import-mobile \
  --from-json working/benchmarks/iphone15-results.json \
  --output working/benchmarks/raw/iphone-15-pocketpal.jsonl --replace

# Partition and compute Pareto frontiers across all devices and models
offload-opt analyze working/benchmarks/raw/*.jsonl --format markdown

# Regenerate all 5 publication charts (SVG + high-DPI PNG) directly from raw JSONL
python3 working/report/generate_charts.py
```

---

## Repository Map

- [`working/code/src/offload_optimiser/`](working/code/src/offload_optimiser/) — Core CLI, hardware profiler, GGUF/HF probe, `llama.cpp` & `PyTorch/HF` adapters, 4-stage optimizer, telemetry monitor, Pareto analyzer.
- [`working/code/tests/`](working/code/tests/) — Automated unit & integration test suite.
- [`working/benchmarks/`](working/benchmarks/) — Reproducible benchmark scripts (`run-linux-rtx5070.sh`, `run-macbook-m2-8gb.sh`), hardware profiles, model manifests, mobile JSON template, and `raw/*.jsonl` (229 verified runs).
- [`working/report/benchmark-report-v1.md`](working/report/benchmark-report-v1.md) — Complete technical report with all 5 charts, Pareto tables, OOM analyses, methodological disclosures, and decision matrix.
- [`working/report/generate_charts.py`](working/report/generate_charts.py) — Zero-dependency SVG + `rsvg-convert` PNG chart generator reading directly from `raw/*.jsonl`.
- [`working/research/`](working/research/) — Primary-source offload taxonomy and benchmark methodology design.

---

## Honest Limitations & Roadmap

### Current Limitations
- **Mobile benchmarking is manual import, not remote automation:** iOS sandboxing prevents running the Python CLI directly on stock iPhone 15 devices; mobile runs are captured in PocketPal AI and validated/imported via `offload-opt import-mobile`. PocketPal AI also does not expose per-process RSS or prefill tok/s, and reuses prompt KV state across repeated prompts (both cold Rep-1 and mean TTFT are reported explicitly).
- **Single-context sweep by default (`ctx=4096` desktop/laptop, `ctx=1024–2048` mobile):** Long-context KV-cache pressure (`16k–32k+` tokens) will shift the optimal `-ngl`/`-ncmoe` and KV-quantization frontier further toward `q8_0`/`q4_0` KV.
- **No quality/perplexity evaluation built in:** OffloadOptimiser measures speed, latency, memory, and stability; it does not run perplexity or MMLU regressions when comparing `f16` vs. `q4_0` KV cache or `Q4_K_M` vs. `NF4`.
- **MacBook `Qwen3-8B` battery early stop:** The 8 GB MacBook Air `Qwen3-8B` stress sweep stopped cleanly after trial #22 (18 swap timeouts, 1 Metal OOM, 3 `ok` including the full 3-rep `-ngl 2 -ub 128` win at `2.01 tok/s`).

### Roadmap
- **`mlx-lm` native Apple Silicon adapter:** Benchmark `mlx-lm` (4-bit + `--max-kv-size` + `--prefill-step-size`) head-to-head against `llama.cpp` Metal on 8–16 GB Macs.
- **Long-context sweep mode (`--ctx-sweep 4096,16384,32768`):** Automatically map how KV growth shifts the Pareto frontier.
- **SBC & additional serving backends:** Hardware runs on Raspberry Pi / Jetson Orin Nano, plus optional `vLLM`, `ExLlamaV2`, and `KTransformers` adapters.
- **Packaging & interactive dashboard:** PyPI release and lightweight static HTML Pareto explorer generated from JSONL logs.
