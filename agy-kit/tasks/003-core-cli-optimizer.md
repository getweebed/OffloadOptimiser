# 003 · Build core OffloadOptimiser CLI, profiler, backends & optimizer

**Owner:** oo-builder
**From:** lead · **Date:** 2026-12-22 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Build the core **OffloadOptimiser** Python package, CLI, hardware profiler, `llama.cpp` + `PyTorch / HuggingFace` offload adapters, 4-stage pruned auto-optimizer, JSONL result logger, and automated test suite inside `working/code/`.

User's verbatim project idea:
> "This idea is for showcase in my portfolio. The idea's focus is local AI optimisation for hardware that is usually incapable of handling said local model: small GPUs, 8 to 16 GB RAM laptops, phones and single-board computers. It is a tool that runs models too big for a GPU’s memory, tries every known way to offload them, and finds the most efficient setup for each model and machine."

## Inputs
- `agy-kit/PLAN.md` (approved scope, hardware targets, checker standards)
- `working/research/offload-taxonomy-v1.md` (PASS-verified offload methods & flags)
- `working/research/benchmark-plan-v1.md` (PASS-verified metrics, JSONL schema, and 4-stage pruned search strategy)
- `agy-kit/tasks/002-review-research.result.md` (checker implementation notes — **read Findings 1–4 carefully**):
  1. For `llama.cpp` MoE `-ot`, use exact regex `\.ffn_.*exps=CPU` (or `-cmoe`/`-ncmoe`), NOT loose `-ot exps=CPU`.
  2. Do NOT enable AirLLM for Qwen3 on macOS (AirLLM macOS only supports Llama/Mistral architectures).
  3. `llama.cpp` `master` removed standalone `--no-mmap`/`--mlock` in favor of `-lm`/`--load-mode`, so **probe `llama-cli --help` at runtime** and adapt flags to the installed build.
  4. For Qwen3 models, pass `--reasoning off` (when supported) or consistent prompt formatting so hybrid thinking mode doesn't skew TTFT across backends.

## Rules / limits
- Only create/edit files inside `working/code/` (plus `agy-kit/STATUS.md`, `agy-kit/QUESTIONS.md`, and `agy-kit/tasks/003-core-cli-optimizer.result.md`).
- **Keep dependencies minimal and clean:** core CLI/profiler/optimizer/tests should run with Python stdlib (and `pytest` if available, or `unittest` compatible). Optional ML deps (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `psutil`, `airllm`, `mlx_lm`) must be imported lazily with clear error messages when absent so the package works on any machine (including 8 GB MacBooks or SBCs without CUDA).
- **Never invent benchmark numbers.** All unit/integration tests using synthetic/mocked backends must be clearly labeled as mocked tests.
- All code must be clean, modular, type-annotated, well-structured, and 100% original IP.
- Do NOT download multi-GB model weights during this task (that happens in Phase 4). Focus on solid, tested code + running `offload-opt profile` on this machine.

## Done when
- [ ] Clean Python package created in `working/code/` (`pyproject.toml`, `src/offload_optimiser/`, `tests/`) runnable via `PYTHONPATH=working/code/src python3 -m offload_optimiser` (and entry point `offload-opt`).
- [ ] **Hardware profiler (`profile` command):** detects OS/arch, CPU model & cores, total/available RAM, GPU model/VRAM (NVIDIA via `nvidia-smi`, Apple Silicon unified memory via `sysctl`, CPU-only fallback), and installed inference tools (`llama-cli`, `llama-bench`, Python ML libs). Verified by running `profile` on this real Linux PC and pasting the real output in `.result.md`.
- [ ] **`llama.cpp` backend adapter:** runtime `--help` flag prober (handles both current `master` `-lm`/`--moe-cache-*`/`-ncffn`/`-fit`/`-fa [on|off|auto]`/`--reasoning` and older `--no-mmap`/`--mlock` builds), command builder (dense `-ngl`, MoE `-cmoe`/`-ncmoe`/`\.ffn_.*exps=CPU`, KV quant `-ctk`/`-ctv`, flash-attn, load-mode, batch/threads), isolated subprocess execution with timeout/OOM detection, live VRAM + RSS memory sampling, and timing output parser.
- [ ] **`PyTorch / HuggingFace` backend adapter:** supports `accelerate` (`device_map` + `max_memory` GPU/CPU/disk + `offload_folder` + `offload_state_dict`), `bitsandbytes` (4-bit NF4 / 8-bit + `llm_int8_enable_fp32_cpu_offload`), `QuantizedCache` / `offloaded` KV cache option, and optional Linux-only AirLLM adapter. Runs each trial in an isolated subprocess so OOMs never crash the optimizer.
- [ ] **4-stage pruned auto-optimizer + JSONL logger + analyzer:** implements the pruned search strategy from `benchmark-plan-v1.md`, supports `--dry-run`, writes atomic JSONL matching the schema in `benchmark-plan-v1.md`, supports importing manual mobile/iPhone JSONL records, and computes Pareto-optimal configs (`analyze` command).
- [ ] **Automated test suite (`tests/`):** covers profiler parsing (Linux/macOS/CPU mocks), `llama.cpp` flag prober (`master` vs legacy), command builders, PyTorch/HF config + OOM handling, 4-stage optimizer pruning & Pareto ranking, JSONL validation, and CLI `--dry-run` / mocked end-to-end flows. Full test suite runs and passes with 0 failures (paste exact command & output in `.result.md`).
- [ ] Result written to `agy-kit/tasks/003-core-cli-optimizer.result.md`, `done:` line added to `agy-kit/STATUS.md`, and lead pinged.

---

## Fix Round 1 (from `004-review-code.result.md` — Verdict: FAIL)
Read `agy-kit/tasks/004-review-code.result.md` in full and fix **all 5 Must-fix items** and **all 3 Should-fix / Small items** below in `working/code/`, adding regression unit tests for every single fix. Append your Fix Round 1 summary and fresh test/CLI outputs to `agy-kit/tasks/003-core-cli-optimizer.result.md`, log `done: 003-core-cli-optimizer (fix round 1)` in `agy-kit/STATUS.md`, and ping lead.

### Must fix
- [ ] **Finding 1 (`pytorch_hf.py` & `pytorch_worker.py`):**
  - Make `pytorch_worker.py` accept `--payload-json '<json>'` (in addition to `--config <path>`) and emit a genuinely runnable `config.command` in `PyTorchHFBackend` that reproduces the exact trial (including `kv_cache`, `max_memory`, `bnb_*`, `offload_folder`). Verify by running the emitted command (or a dry/error test of it) without `EXIT=2: required --config`.
  - Parse `parse_worker_stdout(res.stdout)` **before** falling back to `classify_failure()` on non-timeout exits so structured worker statuses (`oom_vram`, `oom_ram`, `unsupported_flag`) are preserved instead of dead code.
- [ ] **Finding 2 (`optimizer.py`, `analyzer.py`, `schema.py`, `test_optimizer.py`):**
  - Include `(workload.warmup_runs, workload.repetitions)` in `_seen_signatures` so Stage 3 verification is never skipped when `n_prompt<=128, n_gen<=32`.
  - Also verify the lowest-memory usable Stage 1/2 candidate at `verify_wl` if not already in `top2`.
  - In `compute_pareto_summary()` (both in `AutoOptimizer.run()` and `offload-opt analyze`), prefer verification-workload runs over short `stage1`/`stage2` probes (do not pool `n_prompt=128` probes with `n_prompt=512` verifications when picking `fastest_prefill_or_ttft` or `pareto_frontier`).
  - Update `tests/test_optimizer.py` mock TTFT calculation to use `cfg.n_prompt` instead of hardcoded `512.0`, and add a regression test proving a 1-rep `n_prompt=128` probe never beats a faster 3-rep `n_prompt=512` verification run.
- [ ] **Finding 3 (`llamacpp.py`, `profiler.py`, `cli.py`):**
  - Add `llama-completion` to `profiler.CLI_TOOLS`.
  - When `--llama-cli` is left at default (`auto`), prefer `llama-completion` if available (else `llama-cli`), and prefer `-no-cnv` on `llama-completion` for raw prompt prefill parity with `PyTorch/HF` (keeping `--reasoning off` when chat mode is used).
  - If modern `llama-cli` summary output is ever used without `llama_perf_context_print`, derive fallback `ttft_ms` from `n_prompt / pp_tps * 1000 + 1000 / tg_tps` (with a clear note) rather than leaving `ttft_ms_mean` silently `None`.
- [ ] **Finding 4 (`pytorch_hf.py`, `pytorch_worker.py`, `optimizer.py`):**
  - Separate `accelerate_gpu_cpu` (no disk `offload_folder`) from `accelerate_disk` (sets `offload_folder` and tightens `max_memory["cpu"]` below model weight size when `max_cpu_gib` is unset so disk offloading is genuinely exercised).
  - For AirLLM with `airllm_compression in ("4bit", "8bit")`, check `bitsandbytes` in `validate_config` (or fall back to `airllm_compression=None` when `bitsandbytes` is absent).
  - Fix macOS MPS (`is_unified_memory=True`): don't force `max_memory={"cpu": ...}` that excludes `"mps"`, and place `input_ids` on the model's input embedding device (with `"mps"` awareness) in `pytorch_worker.py`.
- [ ] **Finding 5 (`cli.py`, `optimizer.py`, `llamacpp.py`, `pytorch_hf.py`, `gguf_probe.py`):**
  - In `--backend auto`, route `.gguf` files to `llama.cpp` only and HF directories / `org/repo` IDs to `pytorch_hf` only; reject incompatible model formats in each adapter's `validate_config`.
  - Fail fast with a clean `stderr` message and non-zero exit code on nonexistent local file paths in `probe-model` and non-`--dry-run` `optimize` (keep synthetic fallback only for `--dry-run` or valid `org/repo` HF IDs).

### Should fix / Small (fix in the same pass)
- [ ] **Finding 6 (`cli.py`, `analyzer.py`):** Catch `FileNotFoundError` / `ValueError` / `JSONDecodeError` in `analyze` and `import-mobile` (clean `stderr` message + exit code `2`, no raw traceback), and partition/filter `analyze` by `(device.id, model.filename)` (plus optional `--device`/`--model` flags) so a 1.7B phone run never competes against a 14B PC run.
- [ ] **Finding 7 (`monitor.py`):** Add a zero-dependency macOS `ps -o rss= -p <pid>` fallback when `psutil` and `/proc` are absent.
- [ ] **Finding 8 (`profiler.py`, `pytorch_worker.py`):** Only check `"pynvml"` / `"nvidia-ml-py"` when `mod_name == "pynvml"` in `detect_python_libs()`, and clarify/wire `disable_thinking` cleanly in `pytorch_worker.py`.

