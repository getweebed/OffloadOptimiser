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
