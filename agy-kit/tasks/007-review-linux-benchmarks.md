# 007 · Review Phase 4 Linux PC Benchmarks & Live Code Fixes

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-23 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Independently audit `oo-builder`'s Phase 4 Linux PC (RTX 5070 12 GB + 32 GB RAM) benchmark deliverables in `working/benchmarks/` and the 4 live code fixes in `working/code/` against `agy-kit/PLAN.md`, `working/research/benchmark-plan-v1.md`, and `agy-kit/tasks/006-phase4-linux-benchmarks.md`.

## Inputs
- Deliverables to inspect FIRST (before reading `006-phase4-linux-benchmarks.result.md`):
  - `working/benchmarks/hardware-linux-rtx5070.json`
  - `working/benchmarks/models-manifest.json`
  - `working/benchmarks/raw/linux-rtx5070-*.jsonl` (all 5 JSONL files)
  - `working/benchmarks/summary-linux-rtx5070.md`
  - `working/benchmarks/summary-linux-rtx5070.json`
  - `working/benchmarks/run-linux-rtx5070.sh`
  - `working/code/` diff (`git diff f8c6263 -- working/code/`)
- Reference specs:
  - `agy-kit/PLAN.md`
  - `working/research/benchmark-plan-v1.md`
  - `agy-kit/tasks/006-phase4-linux-benchmarks.md`
  - `agy-kit/tasks/006-phase4-linux-benchmarks.result.md` (read AFTER forming your own independent view)

## Rules / limits
- You report findings and NEVER fix them yourself.
- **Check the real thing:**
  1. Run strict schema v1.0 validation across all 5 raw JSONL files (`load_jsonl_records(..., strict=True)`) and verify total record counts, status distributions (`ok`, `oom_vram`, `error`), and non-null required metrics (`pp_tps_mean`, `tg_tps_mean`, `ttft_ms_mean`, `load_time_s`, `peak_vram_mb`, `peak_rss_mb`) on `ok` records.
  2. Independently re-run `offload-opt analyze` against the 5 raw JSONL files and verify `summary-linux-rtx5070.md` and `summary-linux-rtx5070.json` match the raw JSONL numbers exactly (zero invented, rounded-away, or misattributed numbers).
  3. Cross-check `models-manifest.json` against the actual files in `working/benchmarks/models/` (exact byte sizes, filenames, and spot-check at least one SHA-256 or GGUF header) and check `hardware-linux-rtx5070.json` for honest desktop VRAM reporting.
  4. Inspect `run-linux-rtx5070.sh` (`bash -n`, flags, reproducibility, no hardcoded broken paths).
  5. Audit the `working/code/` diff (`git diff f8c6263 -- working/code/`) and run the full unit test suite in both system `python3` and `working/benchmarks/.venv/bin/python` (expect 55/55 passing, 0 failures).
  6. Spot-check at least 1 recorded `config.command` from a `llama.cpp` JSONL record and 1 from `pytorch_hf` JSONL to confirm commands are well-formed and match the recorded strategy/params.
- Rank any findings as **Must fix / Should fix / Small** with exact file path, line number, and owner (`oo-builder`).
- End `agy-kit/tasks/007-review-linux-benchmarks.result.md` with:
  - `**Verdict:** PASS` (or `FAIL` — PASS means zero Must fix items remain)
  - `**Reviewed:**` exact paths reviewed
  - If `PASS`, include `**Fingerprint:**` lines from `agy-kit/bin/kit-hash` for `working/benchmarks/summary-linux-rtx5070.md`, `working/benchmarks/summary-linux-rtx5070.json`, `working/benchmarks/models-manifest.json`, and `working/benchmarks/run-linux-rtx5070.sh`.

## Done when
- [ ] Independently inspected `working/benchmarks/` deliverables and `working/code/` diff before reading `006-phase4-linux-benchmarks.result.md`
- [ ] Validated all 5 raw JSONL files (strict schema v1.0) and independently reproduced `offload-opt analyze` against `summary-linux-rtx5070.{md,json}`
- [ ] Checked `models-manifest.json`, `hardware-linux-rtx5070.json`, `run-linux-rtx5070.sh`, and spot-checked recorded `config.command` entries
- [ ] Audited `working/code/` live fixes and ran full 55-test suite on both system Python and `.venv`
- [ ] Written `agy-kit/tasks/007-review-linux-benchmarks.result.md` with verdict, reviewed paths, and fingerprints (if PASS)
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead
