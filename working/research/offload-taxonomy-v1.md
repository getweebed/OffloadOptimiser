# Offload Technique Taxonomy & Prior-Art Survey (v1)

**Date:** 2026-12-22 · **Author:** `oo-researcher` · **Depth:** Deep (primary-source verified)  
**Purpose:** Actionable reference of verified offloading methods, current CLI flags, Python APIs, platform memory limits, and prior tools for `oo-builder`.

> **Verification key**
> - **Verified (primary):** Directly read from official repo README, docs, source code, or merged PR via `jina` `read_url` on 2026-12-22.
> - **`[UNVERIFIED: ...]`:** Seen only in search summaries, not directly opened/reproduced on target hardware, or subject to version drift. Verify before hard-coding or publishing numbers.
> - **Fact vs. opinion:** Hardware/API specs are cited; recommendations/trade-off notes are labeled clearly as engineering inferences.

---

## 1. `llama.cpp` Offload Methods & Exact Flags

All flags below were verified directly against [`ggml-org/llama.cpp` `tools/cli/README.md` (`master`)](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md) and [`tools/llama-bench/README.md` (`master`)](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md).

> **Important version note (`master`, Dec 2026):** `llama.cpp` has replaced legacy standalone `--mmap`/`--no-mmap`/`--mlock` wording in `tools/cli/README.md` with `-lm, --load-mode MODE` (supporting `dio` DirectIO), and added native MoE expert caching (`--moe-cache-mib`, `--moe-cache-fit`), dense FFN CPU offloading (`-ncffn`), lazy on-demand tensor reading (`-lzm`), `tensor` split mode, and auto-fit (`-fit`, default `on`). `oo-builder` should probe `llama-cli --help` / `llama-bench --help` at runtime rather than assuming every installed build has every `master` flag.

### 1.1 Partial GPU Layer, FFN & MoE Offloading

| Technique | `llama-cli` Flag(s) | Default | Env Var | Behavior & Offload Role |
|---|---|---|---|---|
| **Partial layer offload** | `-ngl, --gpu-layers, --n-gpu-layers N` | `auto` (`-1` in `llama-bench`) | `LLAMA_ARG_N_GPU_LAYERS` | Max layers stored in VRAM. Accepts integer, `auto`, or `all`. Core knob for dense models exceeding VRAM. |
| **All MoE experts on CPU** | `-cmoe, --cpu-moe` | off | `LLAMA_ARG_CPU_MOE` | Keeps all Mixture-of-Experts weights in system RAM while dense/attention layers stay on GPU. |
| **First-N layers' MoE experts on CPU** | `-ncmoe, --n-cpu-moe N` | `0` | `LLAMA_ARG_N_CPU_MOE` | Keeps MoE expert weights of the first `N` layers on CPU; remaining layers' experts stay on GPU. Fine-grained VRAM packing. |
| **MoE GPU expert cache** | `--moe-cache-mib N` | `0` (disabled) | `LLAMA_ARG_MOE_CACHE_MIB` | GPU cache size (MiB) for hot MoE experts kept in CPU RAM. Split across GPUs per `--tensor-split`. |
| **MoE cache CPU miss share** | `--moe-cache-cpu-share F` | `0.00` | `LLAMA_ARG_MOE_CACHE_CPU_SHARE` | Fraction (`0`–`1`) of MoE cache misses computed on CPU instead of uploading experts to GPU once full. |
| **MoE cache auto-fit** | `--moe-cache-fit` | off | `LLAMA_ARG_MOE_CACHE_FIT` | Auto-picks unset MoE cache args (`-ncmoe`, `--moe-cache-mib`, `--load-mode`, `-t`, `-tb`, `-ub`, `-b`) from free memory & CPUs. |
| **Dense FFN CPU offload** | `-ncffn, --n-cpu-ffn N` | `0` | `LLAMA_ARG_N_CPU_FFN` | Keeps dense FFN weights of the first `N` layers in CPU RAM (analog of `-ncmoe` for dense models). |
| **Regex tensor placement** | `-ot, --override-tensor <pattern>=<buft>,...` | disabled | `LLAMA_ARG_OVERRIDE_TENSOR` | Explicit buffer-type override per tensor regex (e.g., routing expert tensors to `CPU`). *Note: `llama-bench` uses `;` as separator, not `,`.* |
| **Auto memory fitting** | `-fit, --fit [on\|off]`, `-fitt, --fit-target MiB,...`, `-fitc, --fit-ctx N` | `fit=on`, `target=1024`, `ctx=4096` | `LLAMA_ARG_FIT`, `LLAMA_ARG_FIT_TARGET`, `LLAMA_ARG_FIT_CTX` | Automatically adjusts unset args to fit device memory. **Trap for optimizer:** `-fit on` (default!) can silently alter `-c` or `-ngl`; always pass `-fit off` during controlled sweeps, and benchmark `-fit on` separately as the baseline! |

### 1.2 KV Cache, Attention & Memory-Mapping

| Technique | `llama-cli` Flag(s) | Default | Behavior & Offload Role |
|---|---|---|---|
| **KV cache quantization** | `-ctk, --cache-type-k TYPE` / `-ctv, --cache-type-v TYPE` | `f16` | Allowed: `f32`, `f16`, `bf16`, `f8_e4m3`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`. Shrinks VRAM/RAM pressure at long contexts. *(KV cache quantization can slightly hurt latency at short contexts; measure against `f16` baseline.)* |
| **KV cache offload toggle** | `-kvo, --kv-offload` / `-nkvo, --no-kv-offload` | enabled | Keeps KV cache off GPU (`-nkvo`) to free VRAM for more model weights at latency cost. |
| **Flash Attention** | `-fa, --flash-attn [on\|off\|auto]` | `auto` | Takes an explicit value (`on`/`off`/`auto`), **not** a bare boolean flag in current `master`. Reduces attention scratch memory and speeds prompt processing. |
| **Model loading mode (`mmap`/`mlock`/`dio`)** | `-lm, --load-mode MODE` | `auto` | Values: `auto` (`mmap` unless unsupported), `none`, `mmap`, `mlock` (prevent swap/compression), `mmap+mlock`, `dio` (DirectIO if available). **Legacy note:** older `--no-mmap` was documented historically (`[UNVERIFIED: check whether installed build accepts --no-mmap as alias]`). |
| **Lazy tensor loading** | `-lzm, --lazy-mode MODE` | `auto` | Values: `on` (read rows of eligible tensors e.g. per-layer embeddings from disk on demand; requires `mmap`), `auto` (only tensors > 4 GiB), `off`. |
| **Weight repacking / host bypass / op offload** | `--repack` / `-nr, --no-repack`; `--no-host`; `--op-offload` / `--no-op-offload` | `repack=on`, `no-host=off`, `op-offload=on` | Controls CPU weight repacking, host buffer bypass, and offloading host tensor ops to device. |

### 1.3 Multi-GPU Split, Context, Batch & Thread Tuning

| Category | `llama-cli` Flag(s) | Default | Notes |
|---|---|---|---|
| **Device selection** | `-dev, --device <d1,d2,...>`, `--list-devices` | auto | `none` disables offloading. *`llama-bench` uses `/` separator.* |
| **Split mode** | `-sm, --split-mode {none,layer,row,tensor}` | `layer` | `layer` (pipelined), `row` (parallel weight rows), `tensor` (experimental weights+KV split). Relevant only with >1 GPU. |
| **Tensor split & main GPU** | `-ts, --tensor-split N0,N1,...`, `-mg, --main-gpu IDX` | `0`, `0` | Proportions across GPUs (`/` in `llama-bench`); main GPU for `none`/`row` intermediates. |
| **Context / batch / ubatch** | `-c, --ctx-size N`, `-b, --batch-size N`, `-ub, --ubatch-size N` | `0` (model), `2048`, `512` | Lowering `-ub` (e.g. `128`/`256`) reduces peak compute buffer VRAM during prefill. |
| **Threads & affinity** | `-t, --threads N`, `-tb, --threads-batch N`, `-C, --cpu-mask`, `--cpu-strict <0\|1>`, `--poll <0..100>` | `-1`, same as `-t`, `""`, `0`, `50` | Critical when layers/experts execute on CPU (7800X3D has 8 physical cores / 16 threads; sweep `4, 6, 8, 12, 16`). |
| **Multi-drive sharding** | `--ple, --shard FNAME,...` | unused | Extra GGUF shards placed on separate drives. |
| **Direct HF download** | `-hf, -hfr, --hf-repo <user>/<model>[:quant]`, `-hff, --hf-file FILE` | unused | Defaults to `Q4_K_M`. Both `llama-cli` and `llama-bench` support it. |

### 1.4 `llama-bench` vs. `llama-cli` Differences (`oo-builder` Trap!)

Verified against [`tools/llama-bench/README.md`](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md):
- **Output formats:** `-o csv|json|jsonl|md|sql` (native structured JSON/JSONL with `avg_ns`, `stddev_ns`, `avg_ts`, `stddev_ts`, `samples_ns`, `samples_ts`).
- **Syntax differences from `llama-cli`:** `-ot` separates rules with `;` (not `,`); `-dev` and `-ts` separate items with `/`; `-p` is `--n-prompt` (not prompt text!).
- **Missing flags in `llama-bench` README:** `-cmoe/--cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`, `-ncffn/--n-cpu-ffn`, `-fit` (only `-fitt` and `-fitc` appear). To benchmark those newer MoE/FFN cache flags, `oo-builder` must invoke `llama-cli` (with `--perf --log-jsonl`) or `llama-server`!
- **Missing metrics in `llama-bench`:** Does **not** measure TTFT, peak VRAM, peak system RAM/RSS, or tokenization/sampling overhead (explicitly noted in README). OffloadOptimiser must wrap execution with external telemetry (e.g., `nvidia-smi` / NVML, `psutil` / `/proc/<pid>/status`).

---

## 2. Apple Silicon (8 GB Unified Memory) & iOS / Mobile (iPhone 15, 6 GB RAM)

### 2.1 Apple Silicon (MacBook M2, 8 GB Unified RAM)
- **Unified memory reality:** CPU and GPU share one physical 8 GB pool—traditional discrete GPU→CPU offloading (`-ngl` partial splits) avoids PCIe copy cost, **except** keeping tensors resident in Metal wired memory vs. un-wired CPU/swap matters dramatically.
- **`mlx-lm` (primary alternative to `llama.cpp` on macOS):** Verified directly from [`ml-explore/mlx-lm` README](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md):
  - Pre-quantized 4-bit models from `mlx-community`, plus `mlx_lm.convert -q` (4-bit quantization).
  - Memory-bounding flags: `--max-kv-size N` (rotating fixed-size KV cache) and `--prefill-step-size N` (default `2048`; lower cuts peak prefill memory).
  - Built-in `mlx_lm.benchmark` command and prompt caching (`mlx_lm.cache_prompt`).
  - **Wired memory limit (macOS 15.0+):** `mlx-lm` explicitly documents `sudo sysctl iogpu.wired_limit_mb=N` to raise the system wired memory limit when running models that fit in RAM but trigger the slow-generation warning.
- **`llama.cpp` Metal ceiling:** Search results report macOS caps `recommendedMaxWorkingSetSize` at roughly ~75% of RAM (~5.3–6 GB on an 8 GB Mac) `[UNVERIFIED: exact MB on user's M2 MacBook must be read directly from ggml_metal_init log]`.
- **Engineering caution (inference):** Do **not** raise `iogpu.wired_limit_mb` aggressively on an 8 GB MacBook—leaving <2–2.5 GB for macOS risks severe swap thrashing or freezes. Treat `sysctl` tuning as opt-in and document baseline default behavior first.

### 2.2 iOS / iPhone 15 (6 GB RAM, A16 Bionic)
- **Jetsam hard ceiling:** iOS's Jetsam daemon kills foreground apps that exceed per-process memory limits—well below physical 6 GB RAM.
- **Required iOS entitlements (Primary-verified!):**
  - [`pocketpal-ai` PR #651](https://github.com/a-ghorbani/pocketpal-ai/pull/651) (merged Mar 27, 2026) added `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing`.
  - **Measured on iPhone 13 Pro (6 GB RAM, `qwen3-1.7b`):** `os_proc_available_memory()` increased from **3,125 MB → 4,200 MB (+1,075 MB headroom)** at launch with peak app memory virtually unchanged (2,148.4 MB → 2,151.0 MB). *(Note: Measured on iPhone 13 Pro, not iPhone 15 `[UNVERIFIED: exact Jetsam ceiling on user's iPhone 15 must be measured]`.)*
  - [`mybigday/llama.rn` README](https://raw.githubusercontent.com/mybigday/llama.rn/main/README.md) (React Native `llama.cpp` binding with Metal support) independently recommends enabling both entitlements for iOS builds.
- **Runtime options for iPhone 15:**
  - **PocketPal AI (`llama.cpp` / `llama.rn`):** Supports GGUF + Metal acceleration + context/batch tuning + both entitlements above (since v1.13.1 / PR #651). Best fit for testing GGUF quants and KV cache sizing on iPhone 15.
  - **MLC-LLM (`MLC Chat`):** Verified from [`mlc-ai/mlc-llm` `docs/deploy/ios.rst`](https://raw.githubusercontent.com/mlc-ai/mlc-llm/main/docs/deploy/ios.rst). Uses TVM-compiled models; `mlc-package-config.json` `overrides` controls context window size (caps KV cache) and `prefill_chunk_size` (caps temporary execution memory, e.g. `128`).
- **Practical limits (inference):** On 6 GB iOS devices, target 0.5B–3B/4B `Q4_K_M` models (~0.5–2.5 GB), keep context modest (`1024–4096`), avoid charging during sustained runs to reduce thermal throttling, and log sustained vs. initial tok/s. *(Exact iPhone 15 A16 Bionic tok/s estimates from web blogs are omitted here as `[UNVERIFIED]`—we will measure them on the user's phone.)*

---

## 3. PyTorch / HuggingFace Offload Methods

### 3.1 `accelerate` Big Model Inference (GPU + CPU + Disk)

Verified directly from [`huggingface/accelerate` `big_modeling.md`](https://raw.githubusercontent.com/huggingface/accelerate/main/docs/source/usage_guides/big_modeling.md), [`big_model_inference.md`](https://raw.githubusercontent.com/huggingface/accelerate/main/docs/source/concept_guides/big_model_inference.md), and [`src/accelerate/big_modeling.py`](https://raw.githubusercontent.com/huggingface/accelerate/main/src/accelerate/big_modeling.py).

- **Core mechanism:** Uses `init_empty_weights()` to build a zero-memory skeleton, assigns each submodule to GPU → CPU → disk (`device_map="auto"`), attaches forward hooks that stream CPU/disk tensors onto the GPU only during execution, then evicts them.
- **Verified functions & key parameters:**
  - `load_checkpoint_and_dispatch(model, checkpoint, device_map=None, max_memory=None, no_split_module_classes=None, offload_folder=None, offload_buffers=False, dtype=None, offload_state_dict=None, skip_keys=None, preload_module_classes=None, force_hooks=False, strict=False, full_state_dict=True, ...)`
  - `dispatch_model(model, device_map, main_device=None, state_dict=None, offload_dir=None, offload_index=None, offload_buffers=False, skip_keys=None, ...)`
  - `cpu_offload(model, execution_device=None, offload_buffers=False, state_dict=None, preload_module_classes=None)` — full model kept in CPU state dict, layers streamed to execution device per forward pass.
  - `cpu_offload_with_hook(model, execution_device=None, prev_module_hook=None)` — keeps model on execution device until the hook/next module evicts it.
  - `disk_offload(model, offload_dir, execution_device=None, offload_buffers=False, preload_module_classes=None)` — parameters memory-mapped on disk in `offload_dir` and pulled on demand.
  - `transformers.AutoModelForCausalLM.from_pretrained(..., device_map="auto", max_memory={0: "10GiB", "cpu": "24GiB"}, offload_folder="./offload", offload_state_dict=True, offload_buffers=True, dtype="auto")` (integrates Accelerate dispatch; `big_modeling.md` directly verifies `device_map="auto"` + `torch_dtype`, while `offload_folder`/`offload_state_dict`/`offload_buffers`/`max_memory` are verified in `accelerate/src/accelerate/big_modeling.py` — `[UNVERIFIED: confirm exact kwarg forwarding in installed transformers version]`).
- **Important nuance:** Always leave ~1–2 GiB VRAM margin in `max_memory` for CUDA kernels, KV cache, and activations; otherwise OOM occurs during prefill even if weights fit. Note also `accelerate` uses `offload_folder` in `load_checkpoint_and_dispatch`/`from_pretrained` vs. `offload_dir` in `dispatch_model`/`disk_offload`—do not mix parameter names!

### 3.2 `bitsandbytes` Quantization + CPU Offload

Verified directly from [`huggingface/transformers` `docs/source/en/quantization/bitsandbytes.md`](https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/quantization/bitsandbytes.md).

- **Hardware support (per current doc):** NVIDIA CUDA 11.8–13.0 (Linux x86-64/aarch64, Windows), Intel XPU, Intel Gaudi HPU, and CPU (Linux x86-64/aarch64, Windows). *Note: not Metal/macOS.*
- **Verified `BitsAndBytesConfig` parameters:**
  - **8-bit (`LLM.int8()`):** `load_in_8bit=True`, `llm_int8_threshold` (default `6.0`; `0.0` speeds inference at potential quality cost), `llm_int8_skip_modules=[...]` (e.g. `["lm_head"]`).
  - **8-bit + CPU offload:** `llm_int8_enable_fp32_cpu_offload=True` paired with a custom `device_map` assigning overflow modules (e.g. `lm_head`) to `"cpu"`. **Critical verified detail:** weights dispatched to CPU are stored in **FP32**, *not* 8-bit! That multiplies CPU RAM usage vs. quantized weights.
  - **4-bit (`QLoRA`):** `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"` (or `"fp4"`), `bnb_4bit_compute_dtype=torch.bfloat16` (default is `float32`—always set `bfloat16`/`float16` for speed!), `bnb_4bit_use_double_quant=True` (saves ~0.4 bits/param extra).
  - **4-bit + CPU offload limitation:** Search/community docs warn 4-bit CPU offload is not supported natively like 8-bit FP32 CPU offload (`[UNVERIFIED: test exact behavior on installed bitsandbytes/transformers version during Phase 3 implementation, especially given recent CPU backend additions]`).

### 3.3 `transformers` KV-Cache Quantization & CPU Offloading

Verified directly from [`huggingface/transformers` `docs/source/en/kv_cache.md`](https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/kv_cache.md).

- **KV-cache CPU offloading:** `cache_implementation="offloaded"` (`DynamicCache`) or `cache_implementation="offloaded_static"` (`StaticCache`) in `model.generate(...)` or `GenerationConfig`. Keeps KV cache for all layers except the active layer on CPU.
- **KV-cache quantization:** `cache_implementation="quantized"` with `QuantizedCache`:
  - `quanto` backend (default): `int2`, `int4`.
  - `hqq` backend: `int1`, `int2`, `int3`, `int4`, `int8`.
  - `fp8` backend: `float8_e4m3fn` per-tensor (zero extra dependencies; rejects `nbits`, `axis_key`, `axis_value`, `q_group_size`, `residual_length`).
  - Official warning: quantizing KV cache can hurt latency at short context lengths when memory is not actually constrained.

### 3.4 AirLLM Layer-by-Layer & Expert Streaming

Verified directly from [`lyogavin/airllm` README (`main`)](https://raw.githubusercontent.com/lyogavin/airllm/main/README.md).

- **How it works:** Splits model checkpoints into per-layer safetensor shards on disk, streams one transformer layer (and, for MoE models in 2026 releases, only routed experts!) onto GPU/device at a time, runs compute, unloads, and proceeds.
- **Verified API / config options:** `AutoModel.from_pretrained(...)` with:
  - `compression`: `None` (default), `'4bit'`, or `'8bit'` (block-wise quantization via `bitsandbytes`; README claims up to 3x speedup).
  - `prefetching`: overlaps shard loading and compute (default on; README notes originally `AirLLMLlama2`-only—check model class support before assuming).
  - `layer_shards_saving_path`: custom path (e.g., fast NVMe).
  - `delete_original`: deletes original downloaded HF weights after splitting to save disk space.
  - `profiling_mode`: outputs per-stage timing breakdown.
- **2026 status:** v3.0 (2026/06) added FP8 support + broader `AutoModel` coverage (Qwen3, Llama 3.x/4, DeepSeek V2/V3, Phi-4, Gemma); 2026/07–08 added per-expert streaming (README reports Kimi K3 2.8T in 3.72 GB VRAM, Qwen3.8-Flash-Next 125B in 5.95 GB VRAM, DeepSeek-V3 671B on ~12 GB `[UNVERIFIED: self-reported README numbers, not independently checked]`). Also supports macOS and CPU-only inference.
- **Trade-offs (inference):** Extreme VRAM reduction at the cost of massive disk I/O latency per token and ~2× temporary disk space during splitting (unless `delete_original=True`). Ideal showcase entry for "extreme fallback: running a model far larger than VRAM+RAM" rather than interactive chat!

### 3.5 Other Notable Offload Frameworks (Survey)

| Library / System | Core Technique | Primary Source | Fit for OffloadOptimiser |
|---|---|---|---|
| **KTransformers (`kt-kernel`)** | Heterogeneous CPU/GPU MoE serving with custom AVX2 (added Mar 2026), AVX512 (Aug 2026), and AMX kernels | [`kvcache-ai/ktransformers` README](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/README.md) · SOSP 2025 paper | Out of core v1 scope (heavier setup/build, targets huge MoEs + large host RAM), great prior-art reference. Worth revisiting for 7800X3D AVX-512 future work! |
| **PowerInfer / PowerInfer-2 / SmallThinker** | Activation-locality hot/cold neuron CPU/GPU split; smartphone flash streaming (`PowerInfer-2`, arXiv:2406.06282) | [`SJTU-IPADS/PowerInfer` README](https://raw.githubusercontent.com/SJTU-IPADS/PowerInfer/main/README.md) | Requires sparsity-tuned/ReLU models (e.g. TurboSparse, SmallThinker) rather than arbitrary off-the-shelf dense/MoE models. Strong conceptual reference. |
| **FlexLLMGen (`FlexGen`)** | IO-efficient GPU/CPU/disk offloading + compression + large-batch scheduling for offline throughput | [`FMInference/FlexLLMGen` README](https://raw.githubusercontent.com/FMInference/FlexLLMGen/main/README.md) · [arXiv:2303.06865](https://arxiv.org/abs/2303.06865) | Batch-throughput oriented (high single-request latency); good prior-art comparison vs. interactive latency focus. |
| **vLLM** | High-throughput serving with weight CPU offloading (`--cpu-offload-gb` reported in docs) | `[UNVERIFIED: docs.vllm.ai snippet only; param not in current main vllm/config/model.py]` | Server-oriented; out of scope for v1 per `PLAN.md`. |
| **MLX-LM** | Apple Silicon native unified-memory execution + 4-bit quant + rotating KV + prefill chunking | [`ml-explore/mlx-lm` README](https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md) | Strongly recommended optional MacBook comparison baseline alongside `llama.cpp` Metal! |

---

## 4. Prior Art & OffloadOptimiser Differentiation

| Tool | Multi-Backend (`llama.cpp` + `PyTorch/HF`)? | Auto-Tunes Offload Strategy? | Measures Peak VRAM + RAM + TTFT + Stability? | Constrained Cross-Device Focus (PC + 8 GB Mac + Phone)? |
|---|---|---|---|---|
| **`llama-bench`** | No (`llama.cpp` only) | No (manual grid sweep) | **No** (`pp`/`tg` tok/s only; omits VRAM/RAM/TTFT & newer `--moe-cache-mib`/`-ncffn`) | CLI builds only |
| **`llama-cli --fit` / `--moe-cache-fit`** | No (`llama.cpp` only) | Heuristic fit only (no empirical tok/s search) | No structured benchmark report | Yes (single run) |
| **Ollama / LM Studio** | Wraps `llama.cpp` (+ MLX on Mac) | Heuristic auto-offload / manual slider | No systematic optimizer or JSON comparison report | Desktop-focused |
| **AirLLM** | No (PyTorch/HF layer streaming only) | No (single strategy) | Basic `profiling_mode` only | Low-VRAM GPU / Mac |
| **KTransformers** | No (custom MoE CUDA + `kt-kernel`) | Manual/recipe configs | Benchmark scripts per model | High-RAM workstations/servers |
| **OffloadOptimiser (ours)** | **Yes** (`llama.cpp` + `PyTorch/HF` + optional `mlx-lm` / mobile log import) | **Yes** (memory-pruned search over layer, MoE, FFN, KV-quant, FA, `load-mode`, `accelerate`, `bnb`, AirLLM) | **Yes** (prefill, decode, TTFT, peak VRAM, peak RSS, OOM status, exact reproducible CLI/config) | **Yes** (RTX 5070 12 GB + 32 GB, M2 8 GB, iPhone 15 6 GB) |

**Portfolio angle:** Existing tools either *implement one offload trick* (AirLLM, KTransformers, PowerInfer, FlexGen) or *silently pick a heuristic* (`llama-cli --fit`, Ollama, LM Studio) or *sweep raw tok/s without memory/TTFT/OOM accounting* (`llama-bench`). **OffloadOptimiser** closes that gap: it profiles the machine, empirically explores the Pareto frontier of **speed vs. memory vs. stability** across *both* inference stacks (`llama.cpp` and `PyTorch/HF`), avoids brute-forcing hundreds of OOM crashes, and emits a reproducible optimal config + evidence table.

---

## 5. Primary Sources Cited

1. `ggml-org/llama.cpp` — `tools/cli/README.md` (`master`): https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md *(accessed 2026-12-22)*
2. `ggml-org/llama.cpp` — `tools/llama-bench/README.md` (`master`): https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md *(accessed 2026-12-22)*
3. `huggingface/accelerate` — `big_modeling.md`: https://raw.githubusercontent.com/huggingface/accelerate/main/docs/source/usage_guides/big_modeling.md *(accessed 2026-12-22)*
4. `huggingface/accelerate` — `big_model_inference.md`: https://raw.githubusercontent.com/huggingface/accelerate/main/docs/source/concept_guides/big_model_inference.md *(accessed 2026-12-22)*
5. `huggingface/accelerate` — `src/accelerate/big_modeling.py`: https://raw.githubusercontent.com/huggingface/accelerate/main/src/accelerate/big_modeling.py *(accessed 2026-12-22)*
6. `huggingface/transformers` — `bitsandbytes.md`: https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/quantization/bitsandbytes.md *(accessed 2026-12-22)*
7. `huggingface/transformers` — `kv_cache.md`: https://raw.githubusercontent.com/huggingface/transformers/main/docs/source/en/kv_cache.md *(accessed 2026-12-22)*
8. `lyogavin/airllm` — `README.md`: https://raw.githubusercontent.com/lyogavin/airllm/main/README.md *(accessed 2026-12-22)*
9. `kvcache-ai/ktransformers` — `README.md`: https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/README.md *(accessed 2026-12-22)*
10. `SJTU-IPADS/PowerInfer` — `README.md`: https://raw.githubusercontent.com/SJTU-IPADS/PowerInfer/main/README.md *(accessed 2026-12-22)*
11. `FMInference/FlexLLMGen` — `README.md`: https://raw.githubusercontent.com/FMInference/FlexLLMGen/main/README.md *(accessed 2026-12-22)*
12. `ml-explore/mlx-lm` — `README.md`: https://raw.githubusercontent.com/ml-explore/mlx-lm/main/README.md *(accessed 2026-12-22)*
13. `a-ghorbani/pocketpal-ai` — PR #651 (merged 2026-03-27): https://github.com/a-ghorbani/pocketpal-ai/pull/651 *(accessed 2026-12-22)*
14. `mybigday/llama.rn` — `README.md`: https://raw.githubusercontent.com/mybigday/llama.rn/main/README.md *(accessed 2026-12-22)*
15. `mlc-ai/mlc-llm` — `docs/deploy/ios.rst`: https://raw.githubusercontent.com/mlc-ai/mlc-llm/main/docs/deploy/ios.rst *(accessed 2026-12-22)*
