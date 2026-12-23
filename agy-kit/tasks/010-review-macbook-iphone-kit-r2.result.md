# Review (Round 2): 010 · MacBook Air M2 (8 GB) Run Kit & iPhone 15 Checklist

**Reviewer:** oo-checker · **Date:** 2026-12-23 · **Brief:** `agy-kit/tasks/010-review-macbook-iphone-kit-r2.md` · **Maker:** `oo-builder` (`008-phase4-macbook-iphone-kit`, Fix Round 1)

---

## Executive Summary
All **5 findings** from Round 1 (`009-review-macbook-iphone-kit.result.md`) — 1 Must fix, 2 Should fix, and 2 Small — have been properly fixed, covered by new unit tests, and independently verified via live CLI and script runs. The full automated test suite now passes **61/61** in both the isolated virtualenv and zero-dependency system Python with zero regressions.

---

## Findings
- **None.** Zero Must fix, zero Should fix, and zero Small findings remain.

---

## Verification of Round 1 Fixes (Independent Evidence)

1. **[Must fix #1 — VERIFIED FIXED] Bare `offload-opt` replaced with runnable paths in iPhone 15 checklist & template:**
   - `working/benchmarks/iphone15-pocketpal-checklist.md` lines 111–128: Section 6 `import-mobile` and `analyze` commands now invoke `./working/benchmarks/.venv/bin/offload-opt` directly and explicitly document the zero-dependency fallback (`PYTHONPATH=working/code/src python3 -m offload_optimiser`).
   - `working/benchmarks/iphone15-results-template.json` line 7: `_instructions` updated to match both `./working/benchmarks/.venv/bin/offload-opt` and `PYTHONPATH=working/code/src python3 -m offload_optimiser`; `python3 -m json.tool working/benchmarks/iphone15-results-template.json` → `OK`.
   - Verified both invocations live (see CLI checks below).

2. **[Should fix #2 — VERIFIED FIXED] macOS Bash 3.2 & `pipefail` edge cases guarded in `working/benchmarks/run-macbook-m2-8gb.sh`:**
   - Lines 95–101: explicit `if [[ -z "$2" ]]` check before `IFS=',' read -r -a raw_list <<< "$2"` plus Bash 3.2-safe empty-array expansion `${raw_list[@]+"${raw_list[@]}"}`.
   - Lines 132–135: `{ pmset -g batt 2>/dev/null || true; } | ...` plus empty-output fallback (`unknown (pmset returned empty)`).
   - Live tests:
     - `bash -n working/benchmarks/run-macbook-m2-8gb.sh` → exit `0`
     - `./working/benchmarks/run-macbook-m2-8gb.sh --help` → exit `0`
     - `./working/benchmarks/run-macbook-m2-8gb.sh --dry-run` → exit `0`
     - `--models ""`, `--models ","`, `--models "   "` → all cleanly exited `2` with `Error: --models list was empty.`
     - Failing mock `pmset` (`exit 1`) on `PATH` under `set -euo pipefail` (`--dry-run --models qwen3-1.7b`) → logged `unknown (pmset returned empty)` and completed with exit `0`.

3. **[Should fix #3 — VERIFIED FIXED] Unfilled `<fill ...>` placeholders & metric-less `status="ok"` rejected in `working/code/src/offload_optimiser/analyzer.py`:**
   - Lines 449–462, 508–509, 520–524, 685–686, 700–709: `_UNFILLED_PLACEHOLDER_RE` / `_reject_unfilled_placeholder()` rejects `<fill...>` / `<todo...>` / `<tbd...>` / `<replace...>` / `<placeholder...>` in `os_version` / `device.driver_or_os_ver` and `tool_version` / `backend.version`, and rejects `status="ok"` with neither `tg_tps`/`tg_tps_samples` nor `pp_tps`/`pp_tps_samples`, across both `create_mobile_record()` and `import_mobile_jsonl()`.
   - Covered by `test_import_mobile_rejects_unfilled_placeholders_and_empty_ok_metrics` (`working/code/tests/test_analyzer_schema.py` lines 303–349) and verified live against both CLIs (all rejected cleanly with exit `2`, zero tracebacks, no output JSONL written).

4. **[Small #4 — VERIFIED FIXED] `--replace` honored in single-record CLI `import-mobile` mode (`working/code/src/offload_optimiser/cli.py`):**
   - Lines 250–254 & 266–269: calls `logger.write_all_atomic([rec])` when `args.replace` is set and `logger.append(rec)` otherwise.
   - Covered by `test_cli_import_mobile_single_record_replace_overwrites_file` (`working/code/tests/test_cli.py` lines 248–297) and verified live in both CLIs (2 appended lines → `--replace` → 1 line).

5. **[Small #5 — VERIFIED FIXED] Unified-memory live MoE cache headroom fallback when `peak_rss_mb` is `None` (`working/code/src/offload_optimiser/optimizer.py`):**
   - Lines 674–679: falls back to `self.model.file_size_bytes / (1024.0 * 1024.0)` when `peak_rss_mb is None` instead of `0.0`.
   - Covered by extended `test_macos_8gb_unified_memory_moe_does_not_overalloca_moe_cache` (`working/code/tests/test_optimizer.py` lines 640–658) confirming zero `moe_cpu_gpu_cache` trials when `peak_rss_mb=None` on 8 GB M2.

---

## Regression & End-to-End Verification

- **Unit test suite (venv Python):**
  - `working/benchmarks/.venv/bin/python -m unittest discover -s working/code/tests -t working/code -v` → **Ran 61 tests in 3.777s — OK (0 failures)**
- **Unit test suite (zero-dependency system Python):**
  - `PYTHONPATH=working/code/src python3 -m unittest discover -s working/code/tests -t working/code -v` → **Ran 61 tests in 2.209s — OK (0 failures)**
- **End-to-end `import-mobile` & `analyze` CLI checks (tested in `/tmp` via both `./working/benchmarks/.venv/bin/offload-opt` and `PYTHONPATH=working/code/src python3 -m offload_optimiser`):**
  - Rejects unfilled `os_version` placeholder (`rc=2`), unfilled `tool_version` placeholder (`rc=2`), and `status="ok"` without throughput (`rc=2`) in both `--from-json` and single-record CLI modes.
  - Valid filled copy (2 `ok` + 1 `jetsam_kill` + 5 `skip`) imports 3 validated schema v1.0 records (`rc=0`), stays at 3 records on repeat `--replace`, and analyzes cleanly (`--format markdown --all-runs`, `rc=0`).
  - Single-record CLI `--replace` atomically overwrites 2 existing lines down to 1 line (`rc=0`).

---

## What Could Not Be Checked
- **Live execution on physical macOS 27.3 (Golden Gate) / Apple M2 (8 GB) hardware** (including stock macOS `/bin/bash` 3.2 runtime, `sysctl`, `vm_stat`, `pmset -g batt`, `system_profiler`, Homebrew `llama-completion` Metal inference, and live Hugging Face downloads): workspace is Linux `x86_64`, so macOS behavior was verified via code inspection, mocked unit tests, failing-`pmset` simulation, and `--dry-run`.
- **Live PocketPal AI UI execution on physical iPhone 15 (6 GB, A16 Bionic):** to be executed manually on-device by the user.

---

**Verdict:** PASS
**Reviewed:** `working/code/src/offload_optimiser/profiler.py`, `working/code/src/offload_optimiser/monitor.py`, `working/code/src/offload_optimiser/backends/base.py`, `working/code/src/offload_optimiser/backends/llamacpp.py`, `working/code/src/offload_optimiser/optimizer.py`, `working/code/src/offload_optimiser/analyzer.py`, `working/code/src/offload_optimiser/cli.py`, `working/benchmarks/run-macbook-m2-8gb.sh`, `working/benchmarks/macbook-m2-8gb-guide.md`, `working/benchmarks/iphone15-pocketpal-checklist.md`, `working/benchmarks/iphone15-results-template.json`
**Fingerprint:** bfd9c824a7f502767dffb6680e274fca8405093e7b46457126499290fe6a7587  working/code/src/offload_optimiser/profiler.py
**Fingerprint:** cc4f44b91fb3ca736ef8e797050175d04afa786ffffa059143369415fc1e24e4  working/code/src/offload_optimiser/monitor.py
**Fingerprint:** e4408974cabf4282a03b993d83d9c2856e7362c3bc9f65b09705ecf4be32ce88  working/code/src/offload_optimiser/backends/base.py
**Fingerprint:** 543be0ea7b0eff6ddf04a80362f9c2fff25fc1dd0d388a0d78ba53a5b7d6798b  working/code/src/offload_optimiser/backends/llamacpp.py
**Fingerprint:** 8f06f2f9500ac59fbd4d1ed446bd9b26bee5f52f753828883d2d2fb9ed9d386f  working/code/src/offload_optimiser/optimizer.py
**Fingerprint:** c0688ffcc58ffd30f1f5b035340e814913d60dc3553dfcd2241968fef204f9ef  working/code/src/offload_optimiser/analyzer.py
**Fingerprint:** 23896d248bb3e239e90ac56cfed881209e70f6470cc0539be232e4c26e8caa4f  working/code/src/offload_optimiser/cli.py
**Fingerprint:** 08c939524eda7866296112fbf18287a51c2499371d1249fb9610de7989b9e740  working/benchmarks/run-macbook-m2-8gb.sh
**Fingerprint:** d6eef2b3449b70751108c4c702c9808e69a0a3aac515cb6587fa4dc00d1a68ca  working/benchmarks/macbook-m2-8gb-guide.md
**Fingerprint:** bf4db5f8c230165a53517f8ad831124c15984bd144c08fd84aad171f144f5a92  working/benchmarks/iphone15-pocketpal-checklist.md
**Fingerprint:** b0aae7d1ea28abb846fc589f5ff27607263c8634c2eb672ced82ef9cc0e6a16d  working/benchmarks/iphone15-results-template.json
