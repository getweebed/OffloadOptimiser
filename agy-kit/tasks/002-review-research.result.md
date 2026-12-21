# 002 · Review offload research (v1) · result

**Owner:** oo-checker · **Date:** 2026-12-22 · **Status:** finished

## What I did
Independently inspected `working/research/offload-taxonomy-v1.md` and `working/research/benchmark-plan-v1.md` first (before opening `agy-kit/tasks/001-offload-research.result.md`), checked them against `agy-kit/PLAN.md` ("What checked means here") and `agy-kit/tasks/001-offload-research.md`, and verified primary sources directly via `jina` `read_url` and `search_web`—including going one level deeper into `llama.cpp` C++ source files (`common/arg.cpp`, `common/common.h`, `tools/llama-bench/llama-bench.cpp`) and `accelerate/src/accelerate/big_modeling.py`.

## Passed items (with concrete proof)
- **`llama.cpp` flags, defaults, and `llama-bench` traps verified against primary docs + C++ source:**
  - Verified `-ngl`, `-cmoe`/`--cpu-moe`, `-ncmoe`/`--n-cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`, `-ncffn`/`--n-cpu-ffn`, `-ot`, `-fit`/`-fitt`/`-fitc` (`fit=on` default!), `-ctk`/`-ctv` (including `f8_e4m3`, `iq4_nl`, `bf16`), `-kvo`/`-nkvo`, `-fa [on|off|auto]`, `-lm` (`auto`, `none`, `mmap`, `mlock`, `mmap+mlock`, `dio`), `-lzm` (`on`, `auto`, `off`), and `-sm {none,layer,row,tensor}` directly in `tools/cli/README.md` (lines 4–90) and `common/arg.cpp` (lines 1380–1470).
  - Verified `llama-bench` separator differences (`;` for `-ot` group rules vs `,` for multi-test sweeps; `/` for `-dev` and `-ts`) and confirmed in `tools/llama-bench/llama-bench.cpp` (lines 220–435) that `-cmoe`, `--moe-cache-*`, `-ncffn`, and `-fit` are indeed absent from `llama-bench` (`offload-taxonomy-v1.md:56-62`).
- **`PyTorch / HuggingFace` & `AirLLM` APIs verified against primary source:**
  - Verified `init_empty_weights`, `load_checkpoint_and_dispatch`, `dispatch_model`, `cpu_offload`, `cpu_offload_with_hook`, `disk_offload`, and the `offload_folder` vs. `offload_dir` parameter distinction in `accelerate/src/accelerate/big_modeling.py` (lines 23–365) (`offload-taxonomy-v1.md:98-105`).
  - Verified `BitsAndBytesConfig` CUDA 11.8–13.0 + CPU backend support, `llm_int8_enable_fp32_cpu_offload=True` storing CPU weights in **float32** (not 8-bit), and `bnb_4bit_compute_dtype` defaulting to `float32` in `transformers` `bitsandbytes.md` (`offload-taxonomy-v1.md:109-117`).
  - Verified `cache_implementation="offloaded"` / `"offloaded_static"` and `QuantizedCache` (`quanto`, `hqq`, `fp8` `float8_e4m3fn` rejecting group-wise kwargs) in `transformers` `kv_cache.md` (`offload-taxonomy-v1.md:118-128`).
  - Verified `AirLLM` `AutoModel.from_pretrained` config options (`compression`, `prefetching`, `layer_shards_saving_path`, `delete_original`, `profiling_mode`) and 2026 v3.0 / per-expert streaming notes in `lyogavin/airllm` `README.md` (`offload-taxonomy-v1.md:129-141`).
- **Apple Silicon & iOS claims verified against primary sources:**
  - Verified `mlx-lm` `--max-kv-size`, `--prefill-step-size` (default `2048`), `mlx_lm.benchmark`, `mlx_lm.cache_prompt`, and `sudo sysctl iogpu.wired_limit_mb=N` (macOS 15.0+) in `ml-explore/mlx-lm` `README.md` (`offload-taxonomy-v1.md:70-74`).
  - Verified `pocketpal-ai` PR #651 (merged Mar 27, 2026): `increased-memory-limit` + `extended-virtual-addressing` raised `os_proc_available_memory()` on iPhone 13 Pro (6 GB RAM, `qwen3-1.7b`) from `3,125 MB → 4,200 MB (+1,075 MB)` with peak memory `2,148.4 MB → 2,151.0 MB`, and properly tagged as `[UNVERIFIED]` for the user's iPhone 15 (`offload-taxonomy-v1.md:80-83`).
  - Verified `llama.rn` iOS entitlements recommendation and `mlc-llm` `ios.rst` `overrides` (`context_window_size`, `prefill_chunk_size: 128`).
- **Honesty & actionability for `oo-builder`:**
  - Zero invented benchmark numbers; approximate HF model sizes are clearly flagged `[UNVERIFIED]` (`benchmark-plan-v1.md:6, 26, 38`), and the JSONL schema example is explicitly labeled placeholder mock data (`benchmark-plan-v1.md:79, 161`).
  - JSONL schema, required metrics, and the 4-stage binary-search + coordinate-refinement pruning strategy (`benchmark-plan-v1.md:52-210`) are concrete and ready for `oo-builder` implementation.

## Findings

1. **Unquoted `-ot exps=CPU` regex shorthand may miss tensors or fail without word-boundary care (`oo-builder` implementation nuance)**
   - **Severity:** Should fix (note for `oo-researcher` if v2 is spun, or direct implementation note for `oo-builder` in Phase 3 brief)
   - **Location:** `working/research/benchmark-plan-v1.md:41, 191`
   - **Owner:** `oo-researcher`
   - **Details:** `benchmark-plan-v1.md` writes `-ot exps=CPU` as shorthand for testing equivalence with `-cmoe`. Checking `llama.cpp` `common/common.h` (lines 713–719), `-cmoe` actually pushes `LLM_FFN_EXPS_REGEX`, which is `\.ffn_(up|down|gate|gate_up)_(ch|)exps`. While `std::regex_search` on `exps` matches most expert weight names, passing the exact regex `\.ffn_.*exps=CPU` (or relying on `-cmoe` / `-ncmoe`) avoids accidentally matching non-FFN tensor names containing `exps` in future architectures.

2. **AirLLM macOS architecture restriction worth flagging alongside macOS support mention**
   - **Severity:** Small
   - **Location:** `working/research/offload-taxonomy-v1.md:140`
   - **Owner:** `oo-researcher`
   - **Details:** Line 140 notes that AirLLM "Also supports macOS and CPU-only inference." In `lyogavin/airllm` `README.md` (`## MacOS` section), AirLLM explicitly notes: *"only Llama-style models (`LlamaForCausalLM`, `MistralForCausalLM`) run on macOS for now; other architectures raise an error before anything is downloaded."* `benchmark-plan-v1.md` already restricts AirLLM to the Linux PC, so this does not affect the planned runs, just worth `oo-builder` knowing not to enable the AirLLM adapter for Qwen3 on macOS.

3. **`llama.cpp` legacy `--no-mmap` removal confirmed in C++ source**
   - **Severity:** Small (informational confirmation of an `[UNVERIFIED]` tag)
   - **Location:** `working/research/offload-taxonomy-v1.md:40`
   - **Owner:** `oo-researcher`
   - **Details:** Line 40 properly flags `[UNVERIFIED: check whether installed build accepts --no-mmap as alias]`. Checking `common/arg.cpp` on `master` confirms `--no-mmap` and `--mlock` standalone flags have been completely removed in favor of `-lm, --load-mode`, reinforcing `offload-taxonomy-v1.md:17`'s advice that `oo-builder` must probe `--help` at runtime to support both current `master` (`-lm none`) and slightly older installed builds (`--no-mmap`).

4. **Qwen3 hybrid thinking mode can skew token generation / reasoning output if left on `auto` in `llama-cli`**
   - **Severity:** Small (actionable note for `oo-builder` benchmark harness)
   - **Location:** `working/research/benchmark-plan-v1.md:28-33, 68-71`
   - **Owner:** `oo-researcher`
   - **Details:** `Qwen3-*` models default to hybrid thinking (`<think>...</think>`), and `llama-cli` `master` has `-rea, --reasoning [on|off|auto]` (default `auto`, `tools/cli/README.md:152`). For pure `n_gen=128` throughput benchmarks with `--ignore-eos` / fixed token count, tok/s per decoded token is unaffected, whereas for TTFT or quality checks `oo-builder` should pass `--reasoning off` (or consistent chat-template flags) across `llama.cpp` and `PyTorch/HF` so both backends execute the exact same prompt format.

## Done when
- [x] Independently inspected both research files before reading `001-offload-research.result.md`: read and annotated `offload-taxonomy-v1.md` and `benchmark-plan-v1.md`, then spot-checked 11 primary URLs via `jina` `read_url` + `search_web` before opening `001-offload-research.result.md`.
- [x] Spot-checked primary sources for key `llama.cpp`, `PyTorch/HF`, and Apple Silicon/iOS flags and claims: checked `llama.cpp` `tools/cli/README.md`, `tools/llama-bench/README.md`, `tools/llama-bench/llama-bench.cpp`, `common/arg.cpp`, `common/common.h`, `accelerate` `big_modeling.py`, `transformers` `bitsandbytes.md` & `kv_cache.md`, `airllm` `README.md`, `ktransformers` `README.md`, `mlx-lm` `README.md`, `pocketpal-ai` PR #651, `llama.rn` `README.md`, and `mlc-llm` `ios.rst`.
- [x] Checked for invented numbers, missing `[UNVERIFIED]` tags, contradictions, or gaps blocking `oo-builder`: zero Must-fix issues; all unmeasured numbers and HF file sizes are honestly tagged `[UNVERIFIED]`.
- [x] Written `agy-kit/tasks/002-review-research.result.md` with numbered findings, verdict, reviewed paths, and fingerprints.
- [x] Added `done:` line to `agy-kit/STATUS.md` and pinged lead.

## Couldn't check
- **Exact Hugging Face repo file byte sizes & SHA-256 hashes:** `huggingface.co` anonymous requests via Jina are HTTP 403 rate-limited in this environment; confirmed via `search_web` that all cited model families (`Qwen/Qwen3-1.7B/4B/8B/14B/32B/30B-A3B`, `allenai/OLMoE-1B-7B-0125-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `deepseek-ai/DeepSeek-V2-Lite-Chat`) exist and are public open-weight releases, and their sizes are properly marked `[UNVERIFIED]` until downloaded in Phase 4.
- **Installed binary versions & live hardware memory ceilings:** Checking the user's installed `llama.cpp` / `transformers` / `bitsandbytes` versions on the Linux PC, `recommendedMaxWorkingSetSize` on the 8 GB M2 MacBook, and actual Jetsam ceiling on the iPhone 15 happens in Phases 3–4.

## Questions
None for the user.

**Verdict:** PASS
**Reviewed:** `working/research/offload-taxonomy-v1.md`, `working/research/benchmark-plan-v1.md`
**Fingerprint:** 87892af77138dee3eb2bd9b0f865740a9a39a2d867e751a406db5fac8affbaf8  working/research/offload-taxonomy-v1.md
**Fingerprint:** c0902f6a510c5bfa467df177e5e34ede8363dd1efeaf016c97228442a424703f  working/research/benchmark-plan-v1.md
