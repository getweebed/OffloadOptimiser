# Result: 008 · Phase 4b: MacBook Air M2 (8 GB) Run Kit & iPhone 15 Checklist

**Owner:** oo-builder · **Date:** 2026-12-23 · **Brief:** `agy-kit/tasks/008-phase4-macbook-iphone-kit.md`

## Summary of What Was Built & Fixed

### 1. macOS / Apple Silicon Code Audit & Fixes (`working/code/`)
Audited all modules (`profiler.py`, `monitor.py`, `backends/base.py`, `backends/llamacpp.py`, `optimizer.py`, `analyzer.py`, `cli.py`) for Apple Silicon M2 (8 GB unified memory, macOS 27.3 Golden Gate) compatibility and mobile JSON importing. Fixed 6 concrete issues:

- **`working/code/src/offload_optimiser/profiler.py`:**
  - Added `parse_macos_swapusage()` (`sysctl -n vm.swapusage`) and `parse_macos_pmset_batt()` (`pmset -g batt`) and wired them into `profile_hardware()` on `darwin`, so MacBook profiles and every benchmark record now capture real `swap_total_mb`, `swap_used_mb`, and `power_state` (`"ac"` / `"battery"` / `"unknown"`).
  - Fixed `_build_device_id()` regex to strip parenthetical annotations like `(Unified Metal GPU)` before slugging, producing clean `darwin-m2` instead of `darwin-m2unifiedmetalgpu`.
  - Made trailing `.` optional on `vm_stat` lines in `parse_macos_sysctl()`.
- **`working/code/src/offload_optimiser/monitor.py`:**
  - Added zero-dependency `_parse_macos_swapusage_used_mb()` and `_read_macos_swap_used_mb()` fallback when `psutil` and Linux `/proc/meminfo` are absent, so `swap_used_delta_mb` is captured on macOS even without `psutil`.
  - Confirmed RSS units are consistent across platforms (`psutil` bytes → MiB, Linux `VmHWM` KiB → MiB, macOS `ps -o rss=` KiB → MiB; `ru_maxrss` is not used).
- **`working/code/src/offload_optimiser/backends/base.py`:**
  - Added macOS Metal buffer allocation failure patterns (`ggml_(?:backend_)?metal.*failed to allocate`, `failed to allocate.*metal`, `failed to (?:create|allocate).*mtlbuffer`) to `_VRAM_OOM_PATTERNS`, so Metal allocation failures classify cleanly as `oom_vram` and trigger Stage 2 monotonic OOM pruning.
- **`working/code/src/offload_optimiser/backends/llamacpp.py`:**
  - Added `parse_llama_metal_working_set_mb()` to extract `recommendedMaxWorkingSetSize` from `ggml_metal_*` stderr logs and record `metal_recommended_max_working_set_mb=<val>` in `TrialOutcome.notes` when present.
  - Verified `monitor_gpu = bool(hardware.gpus and not hardware.is_unified_memory)` skips `nvidia-smi` polling on Apple Silicon.
- **`working/code/src/offload_optimiser/optimizer.py`:**
  - Fixed Apple Silicon unified-memory over-allocation bug in `_stage2_llamacpp_moe()`: both dry-run and live runs now subtract `peak_rss_mb` (or model `weights_mb` in dry-run) and use `unified_safety_margin_mb` (1,750 MiB) instead of `vram_safety_margin_mb` (1,024 MiB) when computing remaining `--moe-cache-mib` headroom, preventing an 8 GB unified-memory MacBook from duplicating MoE experts in RAM and thrashing/hanging.
- **`working/code/src/offload_optimiser/analyzer.py` & `cli.py`:**
  - Upgraded `create_mobile_record()` and `import_mobile_jsonl()` to handle multi-line JSON objects, structured `{device, defaults, runs}` templates (ignoring `_` comment keys), multi-rep sample arrays (`tg_tps_samples`, `pp_tps_samples`, `ttft_ms_samples` with computed mean & stddev), `"skip"`/`"skipped"` entries, and strict rejection of `"pending"`/`"unmeasured"` placeholders.
  - Added `--replace` to `offload-opt import-mobile` for atomic overwrite (`JsonlLogger.write_all_atomic`) so re-importing an edited iPhone results JSON never creates duplicate JSONL lines.
- **Added unit tests** across `test_profiler.py`, `test_monitor_subprocess.py`, `test_llamacpp.py`, `test_optimizer.py`, and `test_analyzer_schema.py` (55 → 59 tests).

### 2. MacBook Air M2 (8 GB) Automated Run Kit & Guide
- **`working/benchmarks/run-macbook-m2-8gb.sh`** (`chmod +x`, macOS Bash 3.2 & BSD `sed`/`tr` compatible):
  - Supports `--help`, `--dry-run`, `--models <subset|all>`, `--fresh`, `--cooldown <sec>` (default `25`), and `--skip-download`.
  - Auto-adds `/opt/homebrew/bin` and `/usr/local/bin` to `PATH`, verifies `llama-completion`/`llama-cli` (guiding `brew install llama.cpp` if missing), and sets up an isolated Python 3.11/3.12 venv at `working/benchmarks/.venv` (gitignored) with `huggingface_hub`, `psutil`, and editable `offload-optimiser`.
  - Captures `working/benchmarks/hardware-macbook-m2-8gb.json` (`offload-opt profile --device-id macbook-m2-8gb --json`) plus `working/benchmarks/hardware-macbook-m2-8gb-system.txt` (`sw_vers`, `uname -a`, `system_profiler SPHardwareDataType`, `sysctl`, `pmset -g batt`, `llama.cpp --version`).
  - Downloads the 4 ungated Apache-2.0 models (`qwen3-1.7b`, `qwen3-4b`, `qwen3-8b` pinned to Linux PC commit `7c41481f57cb95916b40956ab2f0b139b296d974`, and `olmoe-1b-7b`) into `working/benchmarks/models/` (gitignored), resolving exact `Q4_K_M` filenames at runtime and writing exact `repo_id`, `repo_commit_sha`, `filename`, `download_url`, `size_bytes`, `size_gib`, and `sha256` to `working/benchmarks/models-manifest-macbook.json`.
  - Runs `offload-opt optimize` sequentially per model into `working/benchmarks/raw/macbook-m2-8gb-<model>.jsonl`, logging UTC timestamps and `pmset -g batt` AC/battery state to `working/benchmarks/raw/macbook-m2-8gb-session.log` and pausing 25 s between models for fanless M2 Air thermal cooldown.
  - Runs `offload-opt analyze` to generate `working/benchmarks/summary-macbook-m2-8gb.md` and `.json`.
- **`working/benchmarks/macbook-m2-8gb-guide.md`**: concise copy-pasteable guide covering Homebrew setup, 8 GB fanless pre-run prep, clone/pull/dry-run/full/subset commands, troubleshooting, and exact `git add`/`commit`/`push` instructions.

### 3. iPhone 15 (6 GB, A16 Bionic) PocketPal AI Checklist, Template & Importer
- **`working/benchmarks/iphone15-pocketpal-checklist.md`**: covers pre-flight setup (PocketPal AI v1.13.1+ with `increased-memory-limit`), the 3+1 ungated models (`Qwen3-1.7B`, `SmolLM2-1.7B-Instruct`, `Qwen3-4B` stress test, optional `OLMoE-1B-7B-0125-Instruct`, all `Q4_K_M`), exact PocketPal AI test matrix (Metal GPU vs CPU-only, `n_ctx` 2048 vs 1024, KV cache `f16`/`q8_0`/`q4_0`, `mmap` on/off, Qwen3 thinking off), standardized copy-pasteable prompt, 30–60 s thermal cooldowns, iOS `JetsamEvent` crash/RSS recording instructions, and exact `offload-opt import-mobile` + `offload-opt analyze` commands.
- **`working/benchmarks/iphone15-results-template.json`**: ready-to-fill JSON template with zero invented metrics (`status: "pending"` for core runs, `"skip"` for optional runs, `null`/`[]` for all unmeasured numbers), directly consumable by `offload-opt import-mobile --from-json ... --replace`.

---

## Done When Checklist

- [x] **macOS / Apple Silicon code audit complete:** fixed 6 macOS/Apple Silicon & mobile-import bugs in `working/code/` and added unit test coverage.
  - Checked via `working/benchmarks/.venv/bin/python -m unittest discover -s working/code/tests -t working/code -v` → **Ran 59 tests in 3.830s — OK (0 failures)**.
  - Also checked zero-dependency system Python via `PYTHONPATH=working/code/src python3 -m unittest discover -s working/code/tests -t working/code` → **Ran 59 tests in 2.174s — OK (0 failures)**.
- [x] **MacBook Air M2 (8 GB) automated run script (`working/benchmarks/run-macbook-m2-8gb.sh`):**
  - Checked `chmod +x` and `bash -n working/benchmarks/run-macbook-m2-8gb.sh` → exit code `0`.
  - Checked `./working/benchmarks/run-macbook-m2-8gb.sh --help` → exit code `0`, clean usage output.
  - Checked `./working/benchmarks/run-macbook-m2-8gb.sh --dry-run` (all 4 models) and `--dry-run --models qwen3-1.7b,olmoe-1b-7b` → exit code `0`, prints exact profile, download plan, and `offload-opt optimize --dry-run` plans without downloading or running inference.
  - Checked `./working/benchmarks/run-macbook-m2-8gb.sh --models bogus` → rejected with exit code `2`.
- [x] **MacBook quickstart guide (`working/benchmarks/macbook-m2-8gb-guide.md`):** written and verified to match exact script flags, file paths, and `.gitignore` rules.
- [x] **iPhone 15 (6 GB, A16 Bionic) PocketPal AI checklist & importer:**
  - `working/benchmarks/iphone15-pocketpal-checklist.md` written covering all 3+1 models, PocketPal settings, standardized prompt, cooldowns, Jetsam recording, and import/analyze commands.
  - `working/benchmarks/iphone15-results-template.json` verified valid JSON via `python3 -m json.tool working/benchmarks/iphone15-results-template.json`.
  - Verified `offload-opt import-mobile --from-json ... --replace` both in unit test (`test_iphone15_template_rejects_pending_and_imports_filled_strict_schema`) and live CLI smoke test: unfilled template cleanly rejected with exit code `2`; temporary filled copy (3 measured runs + 5 skipped) imported cleanly, passed `load_jsonl_records(..., strict=True)`, and rendered cleanly through `offload-opt analyze`.
- [x] Result written to `agy-kit/tasks/008-phase4-macbook-iphone-kit.result.md`, `done:` logged in `agy-kit/STATUS.md`, and lead pinged.

## What Could Not Be Checked (and Why)
- **Live execution on physical macOS 27.3 (Golden Gate) / Apple M2 (8 GB) hardware:** this workspace is Linux (`x86_64`), so `sysctl`, `vm_stat`, `pmset -g batt`, `system_profiler SPHardwareDataType`, Homebrew `llama-completion` Metal execution, and live Hugging Face downloads were verified via mocked unit tests and `--dry-run` rather than on the physical MacBook Air M2.
- **Live PocketPal AI UI execution on physical iPhone 15:** cannot be automated from Linux; user will execute the checklist directly on their iPhone 15 and import measurements via `offload-opt import-mobile`.
- **Exact Hugging Face commit SHAs / byte sizes for `Qwen3-1.7B`, `Qwen3-4B`, and `OLMoE-1B-7B-0125-Instruct`:** left unpinned/unmeasured in docs and template (`Qwen3-8B` uses the exact commit SHA verified in Phase 4a); `run-macbook-m2-8gb.sh` dynamically resolves and records exact `repo_id`, `repo_commit_sha`, `filename`, `download_url`, `size_bytes`, and `sha256` into `working/benchmarks/models-manifest-macbook.json` at download time.

## Open Questions
- None. Ready for `oo-checker` review before the user runs Phase 4b on their MacBook Air M2 and iPhone 15.

---

## Fix Round 1 (Addressing `009-review-macbook-iphone-kit.result.md`)

All 5 findings from `oo-checker` have been fixed, covered by unit tests, and verified:

1. **[Must fix] Replaced bare `offload-opt` in iPhone 15 checklist & template:**
   - Updated `working/benchmarks/iphone15-pocketpal-checklist.md` (Section 6) and `working/benchmarks/iphone15-results-template.json` (`_instructions`) to call `./working/benchmarks/.venv/bin/offload-opt` directly, with an explicit note documenting the zero-dependency fallback (`PYTHONPATH=working/code/src python3 -m offload_optimiser`).
   - Verified both invocations live against `iphone15-results-template.json` (cleanly rejected unfilled template with exit code `2` and no `command not found`).
2. **[Should fix] Guarded macOS Bash 3.2 / `pipefail` edge cases in `working/benchmarks/run-macbook-m2-8gb.sh`:**
   - Added explicit `if [[ -z "$2" ]]` guard and safe Bash 3.2 array expansion `${raw_list[@]+"${raw_list[@]}"}` in `--models` parsing so empty arguments can never raise an unbound variable error under `set -u`.
   - Guarded `pmset -g batt` in `log_power_state()` with `{ pmset -g batt 2>/dev/null || true; }` (plus empty-output fallback) so a non-zero exit never aborts under `set -euo pipefail`.
   - Verified `bash -n`, `--help`, `--dry-run --models qwen3-1.7b,olmoe-1b-7b`, and clean `rc=2` exits for `--models ""`, `--models ","`, and `--models bogus`.
3. **[Should fix] Rejected unfilled `<fill...>` placeholders and metric-less `status="ok"` runs in `working/code/src/offload_optimiser/analyzer.py`:**
   - Added `_UNFILLED_PLACEHOLDER_RE` / `_reject_unfilled_placeholder()` to reject angle-bracket `<fill...>`/`<todo...>`/`<tbd...>` placeholders in `os_version`/`device.driver_or_os_ver` and `tool_version`/`backend.version` across `create_mobile_record()` and `import_mobile_jsonl()`.
   - Rejected `"status": "ok"` mobile entries that provide neither `tg_tps`/`tg_tps_samples` nor `pp_tps`/`pp_tps_samples` with a clear `ValueError`.
   - Added unit test `test_import_mobile_rejects_unfilled_placeholders_and_empty_ok_metrics` in `working/code/tests/test_analyzer_schema.py`.
4. **[Small] Honored `--replace` in single-record CLI `import-mobile` mode (`working/code/src/offload_optimiser/cli.py`):**
   - Updated `cmd_import_mobile()` to call `JsonlLogger(args.output).write_all_atomic([rec])` when `args.replace` is set in single-record mode (matching `--from-json --replace`).
   - Added unit test `test_cli_import_mobile_single_record_replace_overwrites_file` in `working/code/tests/test_cli.py`.
5. **[Small] Safer unified-memory live MoE headroom fallback (`working/code/src/offload_optimiser/optimizer.py`):**
   - Updated `_stage2_llamacpp_moe()` so when `peak_rss_mb` is `None` on unified memory, `used_unified` falls back to `self.model.file_size_bytes / (1024.0 * 1024.0)` instead of `0.0`.
   - Extended `test_macos_8gb_unified_memory_moe_does_not_overalloca_moe_cache` in `working/code/tests/test_optimizer.py` with a `peak_rss_mb=None` live backend check.

### Fix Round 1 Verification Results
- `working/benchmarks/.venv/bin/python -m unittest discover -s working/code/tests -t working/code -v` → **Ran 61 tests in 3.745s — OK (0 failures)**
- `PYTHONPATH=working/code/src python3 -m unittest discover -s working/code/tests -t working/code -v` → **Ran 61 tests in 2.208s — OK (0 failures)**
- `bash -n working/benchmarks/run-macbook-m2-8gb.sh` → `OK`
- `./working/benchmarks/run-macbook-m2-8gb.sh --help` & `--dry-run --models qwen3-1.7b,olmoe-1b-7b` → `OK`; `--models ""`, `--models ","`, `--models bogus` → `rc=2`
- `python3 -m json.tool working/benchmarks/iphone15-results-template.json` → `OK`
- `./working/benchmarks/.venv/bin/offload-opt import-mobile --from-json working/benchmarks/iphone15-results-template.json ...` and `PYTHONPATH=working/code/src python3 -m offload_optimiser import-mobile ...` → both execute cleanly and reject unfilled template with `rc=2`.
