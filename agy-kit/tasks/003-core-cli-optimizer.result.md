# 003 · Build core OffloadOptimiser CLI, profiler, backends & optimizer · result

**Owner:** oo-builder · **Date:** 2026-12-22 · **Status:** finished

## What I built
Created the complete stdlib-first **OffloadOptimiser** Python package (`offload_optimiser`), CLI (`offload-opt`), hardware profiler, pure-stdlib GGUF/HF model prober, `llama.cpp` + `PyTorch/HF` isolated offload adapters, 4-stage pruned auto-optimizer, JSONL v1.0 atomic logger, Pareto analyzer + mobile import helper, and 35-test automated test suite in `working/code/`:

- `working/code/pyproject.toml` — zero required runtime dependencies (stdlib core), optional extras for `telemetry`, `pytorch`, `bnb`, `airllm`, `apple`, `dev`, and `offload-opt` console entry point.
- `working/code/src/offload_optimiser/schema.py` — dataclasses (`HardwareProfile`, `GPUInfo`, `ModelSpec`, `WorkloadSpec`, `TrialConfig`, `TrialMetrics`, `BenchmarkRecord`), strict schema v1.0 validator, and fsync-backed atomic `JsonlLogger`.
- `working/code/src/offload_optimiser/profiler.py` — Linux (`/proc/meminfo`, `/proc/cpuinfo`, `/sys/class/power_supply` filtering out peripheral `scope=Device` / `hidpp_*` batteries), NVIDIA (`nvidia-smi`), macOS Apple Silicon unified memory (`sysctl` + `vm_stat`), CPU-only fallback, CLI tool discovery (`llama-cli`, `llama-bench`, `llama-server`, `nvidia-smi`), and lazy Python ML library detection via `importlib.util.find_spec`.
- `working/code/src/offload_optimiser/gguf_probe.py` — pure-stdlib GGUF v2/v3 binary header reader (layer count, dense vs. MoE, `expert_count`, KV heads, head dim, quant type, optional SHA-256) + local HF `config.json` reader + KV cache byte estimator.
- `working/code/src/offload_optimiser/monitor.py` — live background telemetry sampler for subprocesses (VRAM total + per-process via `nvidia-smi`, RSS/`VmHWM` via `psutil` + `/proc/<pid>/status`, `/proc/<pid>/io` disk reads, swap delta).
- `working/code/src/offload_optimiser/backends/base.py` — `BackendAdapter` ABC, `classify_failure()` (`oom_vram`, `oom_ram`, `timeout`, `unsupported_flag`, `error`), `run_isolated_subprocess()` with POSIX process-group kill-tree cleanup.
- `working/code/src/offload_optimiser/backends/llamacpp.py` — runtime `llama-cli --help` capability prober (supports both current `master` `-lm`/`--moe-cache-*`/`-ncffn`/`-cmoe`/`-ncmoe`/`-fit [on|off]`/`-fa [on|off|auto]`/`-rea`/`-st` and legacy `--no-mmap`/`--mlock`/bare `-fa`/`-no-cnv`), exact MoE regex `\.ffn_.*exps=CPU` (Finding 1), automatic `--reasoning off` on Qwen3 when supported (Finding 4), `llama-bench` `;` & `/` separator support, classic + modern timing parsers, and isolated warmup+repetition runner.
- `working/code/src/offload_optimiser/backends/pytorch_hf.py` & `pytorch_worker.py` — isolated subprocess PyTorch/HF adapter supporting `accelerate` (`device_map`, `max_memory` GPU/CPU/disk, `offload_folder`, `offload_state_dict`, `offload_buffers`), `bitsandbytes` (4-bit NF4 double-quant with `bfloat16` compute; 8-bit + `llm_int8_enable_fp32_cpu_offload`), `transformers` KV cache (`offloaded`, `offloaded_static`, `quantized` with `fp8`/`quanto`/`hqq`), and Linux-only `AirLLM` (explicitly blocked on macOS per Finding 2, preventing Qwen3 macOS errors). Lazy-imports all ML packages inside `pytorch_worker.py`.
- `working/code/src/offload_optimiser/optimizer.py` — 4-stage pruned auto-optimizer from `benchmark-plan-v1.md`: Stage 0 feasibility pre-filter (with unified vs. discrete safety margins & disk-only detection), Stage 1 anchor baselines, Stage 2 binary search on `-ngl`/`-ncffn`/`-ncmoe` + monotonic OOM pruning + MoE cache sweep + PyTorch sweep, Stage 3 coordinate refinement on top-2 candidates, Stage 4 atomic JSONL logging & Pareto selection, plus `--dry-run`.
- `working/code/src/offload_optimiser/analyzer.py` — 3-objective Pareto ranking (fastest decode, fastest prefill/lowest TTFT, lowest peak memory above `min_usable_tps`), non-dominated Pareto frontier extraction, Markdown/JSON formatter, and manual mobile/iPhone JSONL importer (`create_mobile_record`, `import_mobile_jsonl`).
- `working/code/src/offload_optimiser/cli.py` — subcommands `profile`, `probe-model`, `optimize`, `analyze`, `import-mobile`.
- `working/code/tests/` — 8 test modules (35 tests total, all mocked/synthetic tests clearly labeled).

## Done when
- [x] **Clean Python package created in `working/code/` (`pyproject.toml`, `src/offload_optimiser/`, `tests/`) runnable via `PYTHONPATH=working/code/src python3 -m offload_optimiser` (and entry point `offload-opt`):** Verified package layout, entry point in `working/code/pyproject.toml`, and direct execution via `PYTHONPATH=working/code/src python3 -m offload_optimiser profile` and `optimize --dry-run`.
- [x] **Hardware profiler (`profile` command):** Verified mocked Linux/NVIDIA, macOS 8 GB Apple Silicon unified memory, and CPU-only fallback in `tests/test_profiler.py`, and executed live on this Linux PC (real output pasted below). Also caught and fixed a real Linux bug where a wireless mouse battery (`/sys/class/power_supply/hidpp_battery_0`, `scope=Device`) initially made this AC desktop report `battery`.
- [x] **`llama.cpp` backend adapter:** Verified live capability probing against `/usr/sbin/llama-cli` (build 13368, correctly detecting `-lm`, `-fa [on|off|auto]`, `-fit`, `-cmoe`, `-ncmoe`, `--moe-cache-mib`, `-ncffn`, `--reasoning`, `-st`, and correctly detecting `--moe-cache-fit=false` and legacy `--no-mmap=false`), plus master-vs-legacy unit tests, exact regex `\.ffn_.*exps=CPU`, Qwen3 `--reasoning off`, timing parsers, and real subprocess monitoring/timeout kill tests (`tests/test_llamacpp.py`, `tests/test_monitor_subprocess.py`).
- [x] **`PyTorch / HuggingFace` backend adapter:** Verified `accelerate` GPU/CPU/disk payloads, `bitsandbytes` 4-bit NF4 (`bfloat16` compute) & 8-bit FP32 CPU offload, KV cache `offloaded` & `quantized_fp8` (without invalid group kwargs), macOS AirLLM/bnb guards (Finding 2), lazy-import missing-dependency messages, and isolated subprocess OOM/success handling (`tests/test_pytorch_hf.py`).
- [x] **4-stage pruned auto-optimizer + JSONL logger + analyzer:** Verified Stage 0 disk-only pre-filter, Stage 1–4 dense/MoE binary search & monotonic OOM pruning, PyTorch `bnb_8bit` OOM fallback, `--dry-run` (0 trials launched), atomic JSONL logging + validation, manual mobile/iPhone JSONL import, and 3-objective Pareto ranking (`tests/test_optimizer.py`, `tests/test_analyzer_schema.py`, `tests/test_cli.py`).
- [x] **Automated test suite (`tests/`):** Ran full 35-test `unittest` suite with 0 failures (exact command and output below).
- [x] **Result written, `done:` line added to `agy-kit/STATUS.md`, and lead pinged.**

## Real Verification Outputs

### 1. Live `offload-opt profile` on this Linux PC
Command:
```bash
PYTHONPATH=working/code/src python3 -m offload_optimiser profile
```
Output:
```text
Device ID   : linux-rtx5070
OS / Arch   : linux (x86_64) — Linux-7.3.10-1-cachyos-x86_64-with-glibc2.44
CPU         : AMD Ryzen 7 7800X3D 8-Core Processor (8C / 16T)
System RAM  : 31,190 MiB total (22,713 MiB available, swap 2,615/31,189 MiB)
Disk Free   : 213.93 GiB
Power State : ac
GPU [0]     : NVIDIA GeForce RTX 5070 — 12,227 MiB VRAM, 5,911 MiB free [driver 620.85.02]

CLI Tools:
  [OK] llama-cli      /usr/sbin/llama-cli (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] llama-bench    /usr/sbin/llama-bench (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] llama-server   /usr/sbin/llama-server (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] nvidia-smi     /usr/sbin/nvidia-smi (driver 620.85.02)

Python Libraries:
  [--] torch          not installed
  [--] transformers   not installed
  [--] accelerate     not installed
  [--] bitsandbytes   not installed
  [OK] psutil         7.2.2
  [--] airllm         not installed
  [--] mlx_lm         not installed
  [--] pynvml         not installed
```

### 2. Live `llama-cli` runtime capability probe on this Linux PC
Command:
```bash
PYTHONPATH=working/code/src python3 -c "import json; from offload_optimiser.backends.llamacpp import probe_llamacpp_capabilities; print(json.dumps(probe_llamacpp_capabilities().to_dict(), indent=2))"
```
Confirmed on `/usr/sbin/llama-cli` (`version: 1.2.0-dev (build 13368, commit 7b923e60af)`):
- `supports_load_mode: true`, `supports_no_mmap: false`, `supports_mlock: false`
- `supports_flash_attn_value: true`, `supports_flash_attn_bool: false`
- `supports_fit: true`, `supports_cpu_moe: true`, `supports_n_cpu_moe: true`, `supports_moe_cache_mib: true`, `supports_moe_cache_cpu_share: true`, `supports_moe_cache_fit: false`
- `supports_n_cpu_ffn: true`, `supports_override_tensor: true`, `supports_kv_quant: true`, `supports_no_kv_offload: true`, `supports_lazy_mode: true`, `supports_reasoning: true`, `supports_single_turn: true`, `supports_perf: true`

### 3. Full automated test suite (35 tests, 0 failures)
Command:
```bash
PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v
```
Output:
```text
test_atomic_jsonl_append_and_replace (test_analyzer_schema.TestAnalyzerAndSchema.test_atomic_jsonl_append_and_replace) ... ok
test_manual_mobile_record_and_import (test_analyzer_schema.TestAnalyzerAndSchema.test_manual_mobile_record_and_import) ... ok
test_pareto_ranking_and_frontier (test_analyzer_schema.TestAnalyzerAndSchema.test_pareto_ranking_and_frontier) ... ok
test_schema_validation_rejects_invalid_records (test_analyzer_schema.TestAnalyzerAndSchema.test_schema_validation_rejects_invalid_records) ... ok
test_cli_mocked_optimize_then_import_mobile_then_analyze (test_cli.TestCLI.test_cli_mocked_optimize_then_import_mobile_then_analyze) ... ok
test_cli_optimize_dry_run_dense_and_moe (test_cli.TestCLI.test_cli_optimize_dry_run_dense_and_moe) ... ok
test_cli_profile_json (test_cli.TestCLI.test_cli_profile_json) ... ok
test_probe_hf_config_dir (test_gguf_probe.TestModelProber.test_probe_hf_config_dir) ... ok
test_probe_synthetic_gguf_dense (test_gguf_probe.TestModelProber.test_probe_synthetic_gguf_dense) ... ok
test_probe_synthetic_gguf_moe (test_gguf_probe.TestModelProber.test_probe_synthetic_gguf_moe) ... ok
test_classify_failure_modes (test_llamacpp.TestLlamaCppAdapter.test_classify_failure_modes) ... ok
test_command_builder_legacy_fallback_exact_moe_regex (test_llamacpp.TestLlamaCppAdapter.test_command_builder_legacy_fallback_exact_moe_regex) ... ok
test_command_builder_master_moe_and_qwen3_reasoning_off (test_llamacpp.TestLlamaCppAdapter.test_command_builder_master_moe_and_qwen3_reasoning_off) ... ok
test_llama_bench_command_separators (test_llamacpp.TestLlamaCppAdapter.test_llama_bench_command_separators) ... ok
test_mocked_backend_run_trial_success_and_oom (test_llamacpp.TestLlamaCppAdapter.test_mocked_backend_run_trial_success_and_oom) ... ok
test_parse_perf_and_llama_bench_jsonl (test_llamacpp.TestLlamaCppAdapter.test_parse_perf_and_llama_bench_jsonl) ... ok
test_probe_master_vs_legacy_help (test_llamacpp.TestLlamaCppAdapter.test_probe_master_vs_legacy_help) ... ok
test_real_subprocess_captures_rss_and_stdout (test_monitor_subprocess.TestSubprocessAndMonitor.test_real_subprocess_captures_rss_and_stdout) ... ok
test_real_subprocess_timeout_kills_process_group (test_monitor_subprocess.TestSubprocessAndMonitor.test_real_subprocess_timeout_kills_process_group) ... ok
test_dense_binary_search_monotonic_oom_pruning_and_jsonl (test_optimizer.TestAutoOptimizer.test_dense_binary_search_monotonic_oom_pruning_and_jsonl) ... ok
test_dry_run_launches_zero_trials (test_optimizer.TestAutoOptimizer.test_dry_run_launches_zero_trials) ... ok
test_moe_binary_search_and_cache_sweep (test_optimizer.TestAutoOptimizer.test_moe_binary_search_and_cache_sweep) ... ok
test_pytorch_sweep_and_bnb8_oom_fallback (test_optimizer.TestAutoOptimizer.test_pytorch_sweep_and_bnb8_oom_fallback) ... ok
test_stage0_feasibility_disk_only_prefilter (test_optimizer.TestAutoOptimizer.test_stage0_feasibility_disk_only_prefilter) ... ok
test_live_profile_smoke (test_profiler.TestHardwareProfiler.test_live_profile_smoke) ... ok
test_parse_linux_meminfo_and_cpuinfo (test_profiler.TestHardwareProfiler.test_parse_linux_meminfo_and_cpuinfo) ... ok
test_parse_nvidia_smi (test_profiler.TestHardwareProfiler.test_parse_nvidia_smi) ... ok
test_profile_mocked_cpu_only_fallback (test_profiler.TestHardwareProfiler.test_profile_mocked_cpu_only_fallback) ... ok
test_profile_mocked_linux_nvidia (test_profiler.TestHardwareProfiler.test_profile_mocked_linux_nvidia) ... ok
test_profile_mocked_macos_apple_silicon_8gb (test_profiler.TestHardwareProfiler.test_profile_mocked_macos_apple_silicon_8gb) ... ok
test_airllm_blocked_on_macos_for_qwen3 (test_pytorch_hf.TestPyTorchHFAdapter.test_airllm_blocked_on_macos_for_qwen3) ... ok
test_bnb_blocked_on_macos (test_pytorch_hf.TestPyTorchHFAdapter.test_bnb_blocked_on_macos) ... ok
test_lazy_import_missing_libs_message (test_pytorch_hf.TestPyTorchHFAdapter.test_lazy_import_missing_libs_message) ... ok
test_mocked_subprocess_success_and_cuda_oom (test_pytorch_hf.TestPyTorchHFAdapter.test_mocked_subprocess_success_and_cuda_oom) ... ok
test_payload_accelerate_bnb_and_kv_cache_fp8 (test_pytorch_hf.TestPyTorchHFAdapter.test_payload_accelerate_bnb_and_kv_cache_fp8) ... ok

----------------------------------------------------------------------
Ran 35 tests in 1.654s

OK
```

## Couldn't check
- **Live multi-GB model inference (`llama-cli` & `PyTorch/HF`):** Per task rules, no multi-GB model weights were downloaded in Phase 3; live end-to-end model execution will be exercised in Phase 4.
- **Live `PyTorch / HuggingFace` worker execution (`torch`, `transformers`, `accelerate`, `bitsandbytes`, `airllm`):** Not currently installed in the system Python 3.14 environment (`profile` shows all 5 as `[--] not installed`). Note for Phase 4: we will likely want a dedicated Python venv (e.g. Python 3.11/3.12 if CUDA wheels for `torch`/`bitsandbytes` don't yet support 3.14) to run real PyTorch/HF benchmarks alongside `llama.cpp`.
- **Live macOS Apple Silicon `sysctl`/`vm_stat` execution:** Tested via unit-test mocks on Linux; live execution on the user's 8 GB M2 MacBook happens in Phase 4.
- **`pip install -e working/code` console script (`offload-opt`):** Not installed into system site-packages to keep the host Python clean; entry point is declared in `working/code/pyproject.toml` (`offload-opt = "offload_optimiser.cli:main"`) and verified via `python3 -m offload_optimiser`.

## Open questions / notes for Phase 4
- System Python is **3.14.10** with no `torch`/`transformers`/`accelerate`/`bitsandbytes` installed yet, whereas `/usr/sbin/llama-cli` (build 13368) and `/usr/sbin/llama-bench` are already installed and ready to run.
- On this PC right now, ~5.9 GiB of 12.2 GiB VRAM is free (~5.9 GiB currently used by desktop/apps). Before Phase 4 benchmarks, closing GPU-heavy apps will free ~11+ GiB VRAM for clean reproducible runs.


---

## Fix Round 1 (`2026-12-23` — addressing `004-review-code.result.md`)

Resolved all **5 Must-fix items** and all **3 Should-fix / Small items** from `004-review-code.result.md`, and expanded the automated test suite from **35 tests** to **52 tests** (adding 17 dedicated regression tests across all 8 findings).

### Fix Round 1 Checklist & Verification

#### Must fix
- [x] **Finding 1 (`pytorch_hf.py` & `pytorch_worker.py`):**
  - Updated `pytorch_worker.main()` to accept mutually exclusive `--config <path>` or inline `--payload-json '<json>'`, and updated `PyTorchHFBackend.build_command()` / `run_trial()` to emit a genuinely runnable `config.command` containing `--payload-json '<full JSON>'` (preserving `kv_cache`, `max_memory`, `bnb_*`, `offload_folder`, `dtype`, `disable_thinking`, `warmup_runs`, and `repetitions`).
  - Reordered `PyTorchHFBackend.run_trial()` to check `res.timed_out`, then parse `parse_worker_stdout(res.stdout)` **before** falling back to `classify_failure()` on non-zero exits so structured worker statuses (`oom_vram`, `oom_ram`, `unsupported_flag`) emitted with `exit_code=1` are preserved instead of dead code.
  - **Checked via:** live execution of emitted `PyTorchHFBackend().build_command(...)` command (`EXIT=1` with structured `__OFFLOAD_OPT_RESULT__:{"status": "unsupported_flag", ...}`, no `EXIT=2`), plus unit tests `test_reproducible_command_payload_json_runs_without_config_error` and `test_structured_worker_failures_preserved_on_exit_code_1`.
- [x] **Finding 2 (`optimizer.py`, `analyzer.py`, `schema.py`, `test_optimizer.py`):**
  - Included `(workload.warmup_runs, workload.repetitions)` in `TrialConfig.signature()` and separated `"probe"` vs `"verify"` stage tiers in `AutoOptimizer._seen_signatures` so Stage 3 verification is never skipped even when `n_prompt <= 128, n_gen <= 32`.
  - Added `AutoOptimizer._pick_lowest_memory_candidate()` so the lowest-memory usable Stage 1/2 baseline (e.g., `cpu_only` / `-cmoe`) is also verified at `verify_wl` (`stage="stage3_verify"`) when not already in `top2`.
  - Updated `compute_pareto_summary()` (`_select_ranking_pool()`) to prefer non-probe / verification-workload runs over short `stage1`/`stage2` single-rep probes (and always preserve `stage=<stage>` in `BenchmarkRecord.notes`), preventing `n_prompt=128` probes from beating faster `n_prompt=512` runs on raw `ttft_ms_mean` or polluting `pareto_frontier`.
  - Updated `tests/test_optimizer.py` mock TTFT calculation to use `float(cfg.n_prompt)` instead of hardcoded `512.0`.
  - **Checked via:** regression tests `test_short_probe_never_beats_faster_3rep_512_verification_run` (both with and without stage notes) and `test_stage3_not_skipped_at_short_prompt_and_lowest_memory_verified`.
- [x] **Finding 3 (`llamacpp.py`, `profiler.py`, `cli.py`):**
  - Added `llama-completion` to `profiler.CLI_TOOLS`.
  - Added `resolve_llamacpp_binary("auto")` (and set `--llama-cli` default to `"auto"`), preferring `llama-completion` when available (else `llama-cli`), and updated `build_llama_cli_command()` to prefer `-no-cnv` over `-st` when supported (`llama-completion` / legacy `llama-cli`) for raw prompt prefill parity with `PyTorch/HF` while keeping `-st` + `--reasoning off` when chat mode is used.
  - Added fallback `ttft_ms = n_prompt / pp_tps * 1000 + 1000 / tg_tps` derivation (with explicit `ttft_estimated` note in `TrialOutcome.notes`) when modern `llama-cli` summary output is parsed without `llama_perf_context_print`.
  - **Checked via:** live `offload-opt profile`, live `probe_llamacpp_capabilities("auto")` (resolving `/usr/sbin/llama-completion` build 13368 with `supports_no_conversation: true`), and unit tests `test_auto_prefers_llama_completion_and_no_cnv` and `test_modern_summary_derives_fallback_ttft_with_note`.
- [x] **Finding 4 (`pytorch_hf.py`, `pytorch_worker.py`, `optimizer.py`):**
  - Separated `accelerate_gpu_cpu` (`offload_folder=None`) from `accelerate_disk` (sets `offload_folder` and tightens `max_memory` so `gpu_gib + cpu_gib < weights_gib` when `max_cpu_gib` is unset, ensuring layers genuinely spill to disk).
  - Checked `bitsandbytes` in `PyTorchHFBackend.validate_config()` when `airllm_compression in ("4bit", "8bit")`, and made `AutoOptimizer._run_pytorch_stages()` fall back to `airllm_compression=None` when `bitsandbytes` is absent.
  - Fixed macOS Apple Silicon MPS (`is_unified_memory=True`): `accelerate_gpu_cpu` leaves `max_memory=None` by default (never excluding `"mps"` with `{"cpu": ...}`), `accelerate_disk` includes `"mps"`, and `pytorch_worker._resolve_model_input_device()` places `input_ids` on the model's input embedding device across `"mps"`, `"cuda:N"`, `"cpu"`, and sharded `hf_device_map`s.
  - **Checked via:** unit tests `test_payload_accelerate_bnb_and_kv_cache_fp8`, `test_airllm_compression_requires_bitsandbytes_or_none`, `test_macos_mps_unified_memory_and_input_device_placement`, and `test_auto_backend_routing_and_airllm_without_bnb_fallback`, plus live `--dry-run` on `Qwen/Qwen3-8B --include-extreme`.
- [x] **Finding 5 (`cli.py`, `optimizer.py`, `llamacpp.py`, `pytorch_hf.py`, `gguf_probe.py`):**
  - Routed `.gguf` models to `llama.cpp` only and HF directories / `org/repo` IDs to `pytorch_hf` only under `--backend auto`, and rejected incompatible model formats in both `LlamaCppBackend.validate_config()` and `PyTorchHFBackend.validate_config()` (as well as explicit CLI backend mismatch checks).
  - Added `require_exists=True` validation in `probe_model` for `offload-opt probe-model` and non-`--dry-run` `offload-opt optimize` so nonexistent local paths fail immediately with a clean `stderr` message and exit code `2` (keeping synthetic fallback only for `--dry-run` or valid remote `org/repo` HF IDs).
  - **Checked via:** live CLI negative probes + dry-run checks, and unit tests `test_probe_model_require_exists_rejects_missing_local_paths`, `test_validate_config_rejects_non_gguf_model`, `test_validate_config_rejects_gguf_model`, `test_cli_auto_backend_routes_gguf_vs_hf_in_dry_run`, and `test_cli_clean_errors_without_tracebacks_on_invalid_inputs`.

#### Should fix / Small
- [x] **Finding 6 (`cli.py`, `analyzer.py`):**
  - Caught `FileNotFoundError` / `PermissionError` / `OSError` / `ValueError` / `TypeError` / `JSONDecodeError` in `analyze` and `import-mobile` (clean `Error: ...` on `stderr` + exit code `2`, zero Python tracebacks).
  - Partitioned `analyze` by `(device.id, model.filename)` (`analyze_grouped_records`, `format_grouped_pareto_markdown`, `grouped_pareto_to_dict`) and added `--device` and `--model` CLI filter flags so a 1.7B mobile run never competes against a 14B desktop run.
  - **Checked via:** live `offload-opt analyze /nonexistent/file.jsonl` (`EXIT=2`, no traceback) and unit tests `test_grouped_partition_and_filter_isolates_phone_from_pc`, `test_cli_mocked_optimize_then_import_mobile_then_analyze`, and `test_cli_clean_errors_without_tracebacks_on_invalid_inputs`.
- [x] **Finding 7 (`monitor.py`):**
  - Added zero-dependency POSIX/macOS fallback `_read_ps_rss_mb()` (`ps -o rss= -p <pid>` in KiB) when `psutil` and `/proc/<pid>/status` are absent.
  - **Checked via:** live subprocess test `test_macos_ps_rss_fallback_when_psutil_and_proc_absent` (patching out both `psutil` and `/proc` reader on a real 8 MiB subprocess and verifying `peak_rss_mb > 2.0`).
- [x] **Finding 8 (`profiler.py`, `pytorch_worker.py`):**
  - Fixed `detect_python_libs()` in `profiler.py` so `"nvidia-ml-py"` is checked only when `mod_name == "pynvml"`.
  - Wired `disable_thinking` (and optional `use_chat_template`) cleanly into `pytorch_worker._build_prompt_ids()` and worker `notes`, documenting default raw `tokenizer.encode()` parity with `llama-completion -no-cnv` and forwarding `enable_thinking=False` when `apply_chat_template` is used.
  - **Checked via:** unit tests `test_detect_python_libs_only_maps_pynvml_for_pynvml` and `test_macos_mps_unified_memory_and_input_device_placement`.

---

### Fresh Fix Round 1 Live Verification Outputs

#### 1. Full automated test suite (52/52 passing, and 52/52 passing with `psutil=None`)
Command:
```bash
PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v
```
Output:
```text
test_atomic_jsonl_append_and_replace (test_analyzer_schema.TestAnalyzerAndSchema.test_atomic_jsonl_append_and_replace) ... ok
test_grouped_partition_and_filter_isolates_phone_from_pc (test_analyzer_schema.TestAnalyzerAndSchema.test_grouped_partition_and_filter_isolates_phone_from_pc) ... ok
test_manual_mobile_record_and_import (test_analyzer_schema.TestAnalyzerAndSchema.test_manual_mobile_record_and_import) ... ok
test_pareto_ranking_and_frontier (test_analyzer_schema.TestAnalyzerAndSchema.test_pareto_ranking_and_frontier) ... ok
test_schema_validation_rejects_invalid_records (test_analyzer_schema.TestAnalyzerAndSchema.test_schema_validation_rejects_invalid_records) ... ok
test_cli_auto_backend_routes_gguf_vs_hf_in_dry_run (test_cli.TestCLI.test_cli_auto_backend_routes_gguf_vs_hf_in_dry_run) ... ok
test_cli_clean_errors_without_tracebacks_on_invalid_inputs (test_cli.TestCLI.test_cli_clean_errors_without_tracebacks_on_invalid_inputs) ... ok
test_cli_mocked_optimize_then_import_mobile_then_analyze (test_cli.TestCLI.test_cli_mocked_optimize_then_import_mobile_then_analyze) ... ok
test_cli_optimize_dry_run_dense_and_moe (test_cli.TestCLI.test_cli_optimize_dry_run_dense_and_moe) ... ok
test_cli_profile_json (test_cli.TestCLI.test_cli_profile_json) ... ok
test_probe_hf_config_dir (test_gguf_probe.TestModelProber.test_probe_hf_config_dir) ... ok
test_probe_model_require_exists_rejects_missing_local_paths (test_gguf_probe.TestModelProber.test_probe_model_require_exists_rejects_missing_local_paths) ... ok
test_probe_synthetic_gguf_dense (test_gguf_probe.TestModelProber.test_probe_synthetic_gguf_dense) ... ok
test_probe_synthetic_gguf_moe (test_gguf_probe.TestModelProber.test_probe_synthetic_gguf_moe) ... ok
test_auto_prefers_llama_completion_and_no_cnv (test_llamacpp.TestLlamaCppAdapter.test_auto_prefers_llama_completion_and_no_cnv) ... ok
test_classify_failure_modes (test_llamacpp.TestLlamaCppAdapter.test_classify_failure_modes) ... ok
test_command_builder_legacy_fallback_exact_moe_regex (test_llamacpp.TestLlamaCppAdapter.test_command_builder_legacy_fallback_exact_moe_regex) ... ok
test_command_builder_master_moe_and_qwen3_reasoning_off (test_llamacpp.TestLlamaCppAdapter.test_command_builder_master_moe_and_qwen3_reasoning_off) ... ok
test_llama_bench_command_separators (test_llamacpp.TestLlamaCppAdapter.test_llama_bench_command_separators) ... ok
test_mocked_backend_run_trial_success_and_oom (test_llamacpp.TestLlamaCppAdapter.test_mocked_backend_run_trial_success_and_oom) ... ok
test_modern_summary_derives_fallback_ttft_with_note (test_llamacpp.TestLlamaCppAdapter.test_modern_summary_derives_fallback_ttft_with_note) ... ok
test_parse_perf_and_llama_bench_jsonl (test_llamacpp.TestLlamaCppAdapter.test_parse_perf_and_llama_bench_jsonl) ... ok
test_probe_master_vs_legacy_help (test_llamacpp.TestLlamaCppAdapter.test_probe_master_vs_legacy_help) ... ok
test_validate_config_rejects_non_gguf_model (test_llamacpp.TestLlamaCppAdapter.test_validate_config_rejects_non_gguf_model) ... ok
test_macos_ps_rss_fallback_when_psutil_and_proc_absent (test_monitor_subprocess.TestSubprocessAndMonitor.test_macos_ps_rss_fallback_when_psutil_and_proc_absent) ... ok
test_real_subprocess_captures_rss_and_stdout (test_monitor_subprocess.TestSubprocessAndMonitor.test_real_subprocess_captures_rss_and_stdout) ... ok
test_real_subprocess_timeout_kills_process_group (test_monitor_subprocess.TestSubprocessAndMonitor.test_real_subprocess_timeout_kills_process_group) ... ok
test_auto_backend_routing_and_airllm_without_bnb_fallback (test_optimizer.TestAutoOptimizer.test_auto_backend_routing_and_airllm_without_bnb_fallback) ... ok
test_dense_binary_search_monotonic_oom_pruning_and_jsonl (test_optimizer.TestAutoOptimizer.test_dense_binary_search_monotonic_oom_pruning_and_jsonl) ... ok
test_dry_run_launches_zero_trials (test_optimizer.TestAutoOptimizer.test_dry_run_launches_zero_trials) ... ok
test_moe_binary_search_and_cache_sweep (test_optimizer.TestAutoOptimizer.test_moe_binary_search_and_cache_sweep) ... ok
test_pytorch_sweep_and_bnb8_oom_fallback (test_optimizer.TestAutoOptimizer.test_pytorch_sweep_and_bnb8_oom_fallback) ... ok
test_short_probe_never_beats_faster_3rep_512_verification_run (test_optimizer.TestAutoOptimizer.test_short_probe_never_beats_faster_3rep_512_verification_run) ... ok
test_stage0_feasibility_disk_only_prefilter (test_optimizer.TestAutoOptimizer.test_stage0_feasibility_disk_only_prefilter) ... ok
test_stage3_not_skipped_at_short_prompt_and_lowest_memory_verified (test_optimizer.TestAutoOptimizer.test_stage3_not_skipped_at_short_prompt_and_lowest_memory_verified) ... ok
test_detect_python_libs_only_maps_pynvml_for_pynvml (test_profiler.TestHardwareProfiler.test_detect_python_libs_only_maps_pynvml_for_pynvml) ... ok
test_live_profile_smoke (test_profiler.TestHardwareProfiler.test_live_profile_smoke) ... ok
test_parse_linux_meminfo_and_cpuinfo (test_profiler.TestHardwareProfiler.test_parse_linux_meminfo_and_cpuinfo) ... ok
test_parse_nvidia_smi (test_profiler.TestHardwareProfiler.test_parse_nvidia_smi) ... ok
test_profile_mocked_cpu_only_fallback (test_profiler.TestHardwareProfiler.test_profile_mocked_cpu_only_fallback) ... ok
test_profile_mocked_linux_nvidia (test_profiler.TestHardwareProfiler.test_profile_mocked_linux_nvidia) ... ok
test_profile_mocked_macos_apple_silicon_8gb (test_profiler.TestHardwareProfiler.test_profile_mocked_macos_apple_silicon_8gb) ... ok
test_airllm_blocked_on_macos_for_qwen3 (test_pytorch_hf.TestPyTorchHFAdapter.test_airllm_blocked_on_macos_for_qwen3) ... ok
test_airllm_compression_requires_bitsandbytes_or_none (test_pytorch_hf.TestPyTorchHFAdapter.test_airllm_compression_requires_bitsandbytes_or_none) ... ok
test_bnb_blocked_on_macos (test_pytorch_hf.TestPyTorchHFAdapter.test_bnb_blocked_on_macos) ... ok
test_lazy_import_missing_libs_message (test_pytorch_hf.TestPyTorchHFAdapter.test_lazy_import_missing_libs_message) ... ok
test_macos_mps_unified_memory_and_input_device_placement (test_pytorch_hf.TestPyTorchHFAdapter.test_macos_mps_unified_memory_and_input_device_placement) ... ok
test_mocked_subprocess_success_and_cuda_oom (test_pytorch_hf.TestPyTorchHFAdapter.test_mocked_subprocess_success_and_cuda_oom) ... ok
test_payload_accelerate_bnb_and_kv_cache_fp8 (test_pytorch_hf.TestPyTorchHFAdapter.test_payload_accelerate_bnb_and_kv_cache_fp8) ... ok
test_reproducible_command_payload_json_runs_without_config_error (test_pytorch_hf.TestPyTorchHFAdapter.test_reproducible_command_payload_json_runs_without_config_error) ... ok
test_structured_worker_failures_preserved_on_exit_code_1 (test_pytorch_hf.TestPyTorchHFAdapter.test_structured_worker_failures_preserved_on_exit_code_1) ... ok
test_validate_config_rejects_gguf_model (test_pytorch_hf.TestPyTorchHFAdapter.test_validate_config_rejects_gguf_model) ... ok

----------------------------------------------------------------------
Ran 52 tests in 2.175s

OK
```
Zero-dependency check (`sys.modules['psutil'] = None`): `Ran 52 tests in 2.227s / OK`.

#### 2. Live `offload-opt profile` (now detecting `llama-completion`)
```text
Device ID   : linux-rtx5070
OS / Arch   : linux (x86_64) — Linux-7.3.10-1-cachyos-x86_64-with-glibc2.44
CPU         : AMD Ryzen 7 7800X3D 8-Core Processor (8C / 16T)
System RAM  : 31,190 MiB total (25,433 MiB available, swap 248/31,189 MiB)
Disk Free   : 213.66 GiB
Power State : ac
GPU [0]     : NVIDIA GeForce RTX 5070 — 12,227 MiB VRAM, 6,544 MiB free [driver 620.85.02]

CLI Tools:
  [OK] llama-completion  /usr/sbin/llama-completion (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] llama-cli         /usr/sbin/llama-cli (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] llama-bench       /usr/sbin/llama-bench (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] llama-server      /usr/sbin/llama-server (version: 1.2.0-dev (build 13368, commit 7b923e60af))
  [OK] nvidia-smi        /usr/sbin/nvidia-smi (driver 620.85.02)

Python Libraries:
  [--] torch             not installed
  [--] transformers      not installed
  [--] accelerate        not installed
  [--] bitsandbytes      not installed
  [OK] psutil            7.2.2
  [--] airllm            not installed
  [--] mlx_lm            not installed
  [--] pynvml            not installed
```

#### 3. Live `PyTorchHFBackend` emitted `config.command` execution & CLI error checks
```text
EMITTED CMD: /usr/sbin/python3 -m offload_optimiser.backends.pytorch_worker --payload-json '{"airllm_compression":"4bit",...,"kv_cache":{"cache_config":{"backend":"fp8"},"cache_implementation":"quantized","mode":"quantized_fp8"},...,"max_memory":{"0":"4GiB","cpu":"6GiB"},"mode":"accelerate_disk",...,"offload_folder":"/tmp/offload_opt_disk",...}'
EXIT: 1
STDOUT: __OFFLOAD_OPT_RESULT__:{"status": "unsupported_flag", "error_message": "Missing required ML dependency: No module named 'torch'"}
STDERR:

$ offload-opt probe-model /nonexistent/model.gguf
Error: Model path does not exist: '/nonexistent/model.gguf'. Provide an existing .gguf file, a local HuggingFace directory, a valid org/repo ID, or pass --dry-run.
EXIT=2
$ offload-opt optimize --model /nonexistent/model.gguf
Error: Model path does not exist: '/nonexistent/model.gguf'. Provide an existing .gguf file, a local HuggingFace directory, a valid org/repo ID, or pass --dry-run.
EXIT=2
$ offload-opt analyze /nonexistent/file.jsonl
Error: [Errno 2] No such file or directory: '/nonexistent/file.jsonl'
EXIT=2
```
