# 011 · Review Phase 4b MacBook Air M2 (8 GB) & iPhone 15 (6 GB) Benchmark Results

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-28 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Independently audit the newly pulled Phase 4b real-hardware benchmark datasets from the user's **MacBook Air M2 (8 GB)** (`bdeca27`) and **iPhone 15 (6 GB, A16 Bionic)** (`f462b92`) in `working/benchmarks/` against `agy-kit/PLAN.md`, `working/research/benchmark-plan-v1.md`, `working/benchmarks/macbook-m2-8gb-guide.md`, and `working/benchmarks/iphone15-pocketpal-checklist.md`.

## Inputs
- MacBook Air M2 (8 GB) deliverables (`bdeca27`):
  - `working/benchmarks/hardware-macbook-m2-8gb.json`
  - `working/benchmarks/hardware-macbook-m2-8gb-system.txt`
  - `working/benchmarks/models-manifest-macbook.json`
  - `working/benchmarks/raw/macbook-m2-8gb-qwen3-1.7b.jsonl`
  - `working/benchmarks/raw/macbook-m2-8gb-qwen3-4b.jsonl`
  - `working/benchmarks/raw/macbook-m2-8gb-qwen3-8b.jsonl`
  - `working/benchmarks/raw/macbook-m2-8gb-olmoe-1b-7b.jsonl`
  - `working/benchmarks/raw/macbook-m2-8gb-session.log`
  - `working/benchmarks/summary-macbook-m2-8gb.md`
  - `working/benchmarks/summary-macbook-m2-8gb.json`
- iPhone 15 (6 GB) deliverables (`f462b92`):
  - `working/benchmarks/iphone15-results.json`
  - `working/benchmarks/raw/iphone-15-pocketpal.jsonl`
  - `working/benchmarks/summary-iphone-15.md`
  - `working/benchmarks/summary-iphone-15.json`
- Reference specs:
  - `agy-kit/PLAN.md`
  - `working/research/benchmark-plan-v1.md`
  - `working/benchmarks/macbook-m2-8gb-guide.md`
  - `working/benchmarks/iphone15-pocketpal-checklist.md`

## Rules / limits
- You report findings and NEVER fix them yourself.
- **Check the real thing:**
  1. Run strict schema v1.0 validation (`load_jsonl_records(..., strict=True)`) across all 4 MacBook raw JSONL files and `working/benchmarks/raw/iphone-15-pocketpal.jsonl`. Verify total record counts, status distributions (`ok`, `timeout`, `oom_vram`, `error`), and non-null required metrics on `ok` records (honest `null` for `peak_vram_mb` on unified memory / iOS where unavailable, non-null `tg_tps_mean` / `ttft_ms_mean` / etc.).
  2. Independently re-run `offload-opt analyze` (via `working/benchmarks/.venv/bin/offload-opt` or `PYTHONPATH=working/code/src python3 -m offload_optimiser`) against the 4 MacBook raw JSONL files and against `iphone-15-pocketpal.jsonl`, and verify `summary-macbook-m2-8gb.{md,json}` and `summary-iphone-15.{md,json}` match the freshly generated analysis exactly (zero invented, misattributed, or stale numbers).
  3. Independently re-run `offload-opt import-mobile` (to a temp file under `/tmp`) on `working/benchmarks/iphone15-results.json` and confirm it succeeds with zero placeholder/validation errors and produces records matching `working/benchmarks/raw/iphone-15-pocketpal.jsonl` (ignoring run-ID timestamps if regenerated).
  4. Audit `hardware-macbook-m2-8gb.json` against `hardware-macbook-m2-8gb-system.txt`, audit `models-manifest-macbook.json` for completeness and consistency with the raw JSONL model fields, and check `macbook-m2-8gb-session.log` for anomalies or undocumented failures.
  5. Spot-check recorded `config.command` entries in MacBook JSONL records (including the headline winners like `Qwen3-8B` `-ngl 2 -ub 128`, `OLMoE-1B-7B` `-ncmoe 0 -ub 256` & `-t 4`) and confirm they match the recorded strategy/params and contain no broken/fabricated data.
  6. Also cross-check that the combined 3-device dataset (Linux RTX 5070 + MacBook Air M2 + iPhone 15) loads cleanly together in `offload-opt analyze` (to a temp path) with zero schema collisions or target-partitioning bugs, so Phase 5 report & charts can consume all 3 devices safely.
  7. State clearly anything that could *not* be checked on this Linux host (e.g., re-running live macOS Metal or iOS PocketPal inference).
- Rank any findings as **Must fix / Should fix / Small** with exact file path, line number, and owner (`oo-builder` or `lead`).
- End `agy-kit/tasks/011-review-phase4b-benchmarks.result.md` with:
  - `**Verdict:** PASS` (or `FAIL` — PASS means zero Must fix items remain)
  - `**Reviewed:**` exact paths reviewed
  - If `PASS`, include `**Fingerprint:**` lines from `agy-kit/bin/kit-hash` for `working/benchmarks/summary-macbook-m2-8gb.md`, `working/benchmarks/summary-macbook-m2-8gb.json`, `working/benchmarks/summary-iphone-15.md`, `working/benchmarks/summary-iphone-15.json`, and `working/benchmarks/iphone15-results.json`.

## Done when
- [ ] Validated all 4 MacBook JSONL files + `iphone-15-pocketpal.jsonl` with strict schema v1.0
- [ ] Independently reproduced `offload-opt analyze` for MacBook, iPhone 15, and combined 3-device dataset
- [ ] Independently reproduced `offload-opt import-mobile` on `iphone15-results.json`
- [ ] Audited `hardware-macbook-m2-8gb.json`, `models-manifest-macbook.json`, `macbook-m2-8gb-session.log`, and spot-checked `config.command` entries
- [ ] Written `agy-kit/tasks/011-review-phase4b-benchmarks.result.md` with verdict, reviewed paths, and fingerprints (if PASS)
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead
