# Review: 009 · MacBook Air M2 (8 GB) Run Kit, iPhone 15 Checklist & macOS Code Audit

**Reviewer:** oo-checker · **Date:** 2026-12-23 · **Brief:** `agy-kit/tasks/009-review-macbook-iphone-kit.md` · **Maker:** `oo-builder` (`008-phase4-macbook-iphone-kit`)

---

## Executive Summary
The macOS / Apple Silicon code fixes, unit tests (59/59 passing in both venv and zero-dependency system Python), MacBook Air M2 run script, MacBook guide, and iPhone 15 template/importer are very strong and honest (zero invented numbers, sizes, or SHAs). However, there is **1 Must fix** item that will immediately hit the user with `command not found` when following Section 6 of the iPhone 15 checklist on a standard shell, plus **3 Should fix** and **2 Small** hardening improvements worth bundling in the same quick fix pass.

---

## Findings

### 1. [Must fix] Copy-pasteable iPhone 15 import/analyze commands invoke bare `offload-opt`, which is not on `PATH`
- **Owner:** `oo-builder`
- **Location:**
  - `working/benchmarks/iphone15-pocketpal-checklist.md` lines 110–126
  - `working/benchmarks/iphone15-results-template.json` line 7 (`_instructions`)
- **What's wrong:** Both `run-linux-rtx5070.sh` and `run-macbook-m2-8gb.sh` install `offload-opt` strictly inside the isolated virtualenv `working/benchmarks/.venv/bin/offload-opt` (not globally). On a fresh shell on either the Linux PC or MacBook Air M2 (`command -v offload-opt` → not found), copy-pasting `offload-opt import-mobile ...` or `offload-opt analyze ...` from Section 6 will immediately fail with `command not found: offload-opt`. Neither `iphone15-pocketpal-checklist.md` nor `macbook-m2-8gb-guide.md` instructs the user to activate `working/benchmarks/.venv` first.
- **Suggested fix:** Use `./working/benchmarks/.venv/bin/offload-opt` directly in the copy-paste commands (and mention `PYTHONPATH=working/code/src python3 -m offload_optimiser` as the zero-dependency fallback if `.venv` hasn't been created yet), and update line 7 of `iphone15-results-template.json` to match.

### 2. [Should fix] Two macOS Bash 3.2 / `pipefail` edge cases in `run-macbook-m2-8gb.sh`
- **Owner:** `oo-builder`
- **Location:** `working/benchmarks/run-macbook-m2-8gb.sh` lines 96–97 and line 128
- **What's wrong:**
  1. **Lines 96–97 (`--models ""` on macOS Bash 3.2):** Under `set -euo pipefail`, macOS's default `/bin/bash` 3.2 treats expanding an empty array (`"${raw_list[@]}"`) as an unbound variable error (`raw_list[@]: unbound variable`). Passing `--models ""` on stock macOS Bash 3.2 will abort on line 97 instead of printing line 107's clean `Error: --models list was empty.` Guard with `if [[ -z "$2" ]]; then ...` before `read -r -a`, or expand `${raw_list[@]+"${raw_list[@]}"}`.
  2. **Line 128 (`log_power_state` under `pipefail`):** `power_line="$(pmset -g batt 2>/dev/null | tr '\n' ' ' | tr -s '[:space:]' ' ' | sed 's/ $//')"` lacks `|| true` (unlike line 250 which has `pmset -g batt 2>&1 || true`). If `pmset -g batt` ever exits non-zero, `set -euo pipefail` will abort the entire benchmark session. Guard `pmset -g batt` with `|| true` inside the pipeline (e.g., `{ pmset -g batt 2>/dev/null || true; } | ...`).

### 3. [Should fix] `import_mobile_jsonl()` allows unfilled `<fill exact ...>` template strings in `os_version` / `tool_version`
- **Owner:** `oo-builder`
- **Location:** `working/code/src/offload_optimiser/analyzer.py` lines 266–284 (with `working/benchmarks/iphone15-results-template.json` lines 16 & 21)
- **What's wrong:** While `status="pending"` is cleanly rejected, testing a filled copy where `device.os_version` remained `"iOS <fill exact version e.g. 18.x>"` and `defaults.tool_version` remained `"<fill exact PocketPal AI version e.g. 1.13.1>"` returned exit code `0` and wrote those literal placeholder strings into the strict JSONL output (`driver_or_os_ver` and `backend.version`).
- **Suggested fix:** Reject angle-bracket `<fill...>` placeholder values in `os_version` and `tool_version` (and optionally reject `"status": "ok"` entries that have neither `tg_tps`/`tg_tps_samples` nor `pp_tps`/`pp_tps_samples`) with a clear `ValueError`, plus a unit test.

### 4. [Small] `offload-opt import-mobile --replace` is ignored in single-record CLI mode
- **Owner:** `oo-builder`
- **Location:** `working/code/src/offload_optimiser/cli.py` line 250
- **What's wrong:** `--replace` works cleanly with `--from-json`, but when invoked without `--from-json` (single-record flags), line 250 always calls `JsonlLogger(args.output).append(rec)` even if `--replace` is passed. Using `write_all_atomic([rec])` when `args.replace` is set keeps CLI behavior consistent.

### 5. [Small] Unified-memory live MoE cache headroom fallback when `peak_rss_mb` is `None`
- **Owner:** `oo-builder`
- **Location:** `working/code/src/offload_optimiser/optimizer.py` line 673
- **What's wrong:** In `_stage2_llamacpp_moe()`, `used_unified = float((rec_cmoe.metrics.get("peak_rss_mb") if rec_cmoe else None) or 0.0)` falls back to `0.0` if RSS monitoring failed to return a sample, which would ignore the model's weight footprint in RAM. Falling back to `self.model.file_size_bytes / (1024.0 * 1024.0)` (matching the dry-run branch on line 594) when `peak_rss_mb` is `None` is strictly safer on 8 GB unified memory.

---

## Verified & Passed Checks (Independent Evidence)

1. **Unit test suite (both venv & zero-dep system Python):**
   - `working/benchmarks/.venv/bin/python -m unittest discover -s working/code/tests -t working/code -v` → **Ran 59 tests in 3.693s — OK (0 failures)**
   - `PYTHONPATH=working/code/src python3 -m unittest discover -s working/code/tests -t working/code -v` → **Ran 59 tests in 2.167s — OK (0 failures)**
2. **Code diff audit (`git diff working/code/`):**
   - `profiler.py`: `parse_macos_swapusage()`, `parse_macos_pmset_batt()`, `_build_device_id()` parenthetical stripping (`darwin-m2`), optional trailing `.` in `vm_stat`, and `darwin` wiring in `profile_hardware()` all verified clean.
   - `monitor.py`: `_parse_macos_swapusage_used_mb()` and `_read_macos_swap_used_mb()` zero-dep fallback verified; RSS units (`psutil` bytes→MiB, Linux `VmHWM` KiB→MiB, POSIX `ps -o rss=` KiB→MiB) consistent with no `ru_maxrss` bug.
   - `backends/base.py`: 3 Metal allocation OOM regexes properly map to `oom_vram` before generic RAM OOM patterns.
   - `backends/llamacpp.py`: `parse_llama_metal_working_set_mb()` extracts `recommendedMaxWorkingSetSize` into `TrialOutcome.notes`; `monitor_gpu = bool(hardware.gpus and not hardware.is_unified_memory)` avoids `nvidia-smi` on Apple Silicon.
   - `optimizer.py`: `_stage2_llamacpp_moe()` now uses `unified_safety_margin_mb` (1,750 MiB) and accounts for unified RAM weights/RSS in both dry-run and live paths.
   - `analyzer.py` & `cli.py`: structured `{device, defaults, runs}` parsing, `_` comment stripping, multi-rep mean/stddev, `"skip"` handling, `"pending"` rejection, and `--from-json --replace` atomic overwrite all verified.
3. **`working/benchmarks/run-macbook-m2-8gb.sh` checks:**
   - Executable permissions verified (`-rwxr-xr-x`), `bash -n` exited `0`.
   - Scanned for Bash 4+ / GNU-only idioms (`declare -A`, `mapfile`, `${var,,}`, `sed -i`, `stat -c`, `sha256sum`, `readlink -f`, `grep -P`): **0 matches**.
   - `--help` exited `0`; `--dry-run` (all 4 models) and `--dry-run --models qwen3-1.7b,qwen3-4b --cooldown 0` exited `0` without downloading or writing raw files.
   - Error handling verified: `--models bogus`, `--models ""`, `--models ","`, `--cooldown abc`, missing `--models` arg, and `--nope` all exited `2`.
   - `Qwen3-8B` pinned SHA `7c41481f57cb95916b40956ab2f0b139b296d974` verified character-for-character against Phase 4a `working/benchmarks/models-manifest.json` line 8.
4. **Docs, `.gitignore` & Primary Source Verification:**
   - `working/benchmarks/macbook-m2-8gb-guide.md`: all flags, generated filenames, and `git add` paths match `run-macbook-m2-8gb.sh` and `.gitignore` exactly.
   - `working/benchmarks/iphone15-pocketpal-checklist.md`: standardized prompt matches `WorkloadSpec.prompt_text` in `schema.py` character-for-character; all 8 runs match `iphone15-results-template.json` 1:1; `JetsamEvent` 16 KiB page calculation (`rpages * 16384 / (1024 * 1024)`) verified; PocketPal AI v1.13.1 / PR #651 (`increased-memory-limit`, `extended-virtual-addressing`) confirmed via GitHub search; Hugging Face repos (`Qwen/Qwen3-1.7B-GGUF` + `unsloth`, `Qwen/Qwen3-4B-GGUF`, `allenai/OLMoE-1B-7B-0125-Instruct-GGUF`, `HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF`) confirmed.
5. **Template & `import-mobile` end-to-end CLI verification (in `/tmp`):**
   - `python3 -m json.tool working/benchmarks/iphone15-results-template.json` → valid JSON.
   - Unfilled template rejected with rc=`2` (`Run #1 (Qwen3-1.7B-Q4_K_M.gguf) has status='pending'`); output JSONL was not created.
   - Filled temporary copy (3 `ok` + 1 `jetsam_kill` + 4 `skip`) imported cleanly (4 records), reloaded via `load_jsonl_records(..., strict=True)`, stayed at 4 records after re-running with `--replace`, and succeeded in `offload-opt analyze` (`--format markdown --all-runs` and `--format json`).
   - All-skipped file cleanly rejected with rc=`2`.

---

## What Could Not Be Checked
- **Live execution on physical macOS 27.3 (Golden Gate) / Apple M2 (8 GB) hardware** (including stock macOS `/bin/bash` 3.2 runtime, `sysctl`, `vm_stat`, `pmset -g batt`, `system_profiler`, Homebrew `llama-completion` Metal inference, and live Hugging Face downloads): workspace is Linux `x86_64`, so macOS behavior was checked via code inspection, mocked unit tests, and `--dry-run`.
- **Live PocketPal AI UI execution on physical iPhone 15 (6 GB, A16 Bionic):** must be run manually by the user on-device.

---

**Verdict:** FAIL
**Reviewed:** `working/code/src/offload_optimiser/profiler.py`, `working/code/src/offload_optimiser/monitor.py`, `working/code/src/offload_optimiser/backends/base.py`, `working/code/src/offload_optimiser/backends/llamacpp.py`, `working/code/src/offload_optimiser/optimizer.py`, `working/code/src/offload_optimiser/analyzer.py`, `working/code/src/offload_optimiser/cli.py`, `working/benchmarks/run-macbook-m2-8gb.sh`, `working/benchmarks/macbook-m2-8gb-guide.md`, `working/benchmarks/iphone15-pocketpal-checklist.md`, `working/benchmarks/iphone15-results-template.json`
