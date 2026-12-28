# 013 · Review Phase 5 Charts, Technical Report & Portfolio README

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-28 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Independently audit `oo-builder`'s Phase 5 portfolio deliverables in `working/report/` against `agy-kit/PLAN.md` (especially Section 5 "What checked means"), `agy-kit/tasks/012-phase5-report-charts-readme.md`, `working/research/offload-taxonomy-v1.md`, and the verified 3-device benchmark dataset in `working/benchmarks/raw/*.jsonl`.

## Inputs
- Deliverables to inspect FIRST (before reading `012-phase5-report-charts-readme.result.md`):
  - `working/report/generate_charts.py`
  - `working/report/charts/v1/chart-01-rtx5070-speedup-v1.{svg,png}`
  - `working/report/charts/v1/chart-02-rtx5070-pareto-v1.{svg,png}`
  - `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.{svg,png}`
  - `working/report/charts/v1/chart-04-iphone15-mobile-v1.{svg,png}`
  - `working/report/charts/v1/chart-05-cross-device-overview-v1.{svg,png}`
  - `working/report/benchmark-report-v1.md`
  - `working/report/README-v1.md`
- Ground truth & specs:
  - `agy-kit/PLAN.md`
  - `agy-kit/tasks/012-phase5-report-charts-readme.md`
  - `agy-kit/tasks/011-review-phase4b-benchmarks.result.md` (Findings #1–#4)
  - `working/benchmarks/raw/*.jsonl`, `working/benchmarks/summary-*.json`, `working/benchmarks/iphone15-results.json`
  - `working/research/offload-taxonomy-v1.md`
  - `working/code/src/offload_optimiser/cli.py`
  - `agy-kit/tasks/012-phase5-report-charts-readme.result.md` (read AFTER forming your own independent view)

## Rules / limits
- You report findings and NEVER fix them yourself.
- **Check the real thing:**
  1. **Reproducible chart generation & zero hardcoded metrics:** Inspect `working/report/generate_charts.py` to verify all plotted values/counts/speedups come dynamically from `working/benchmarks/raw/*.jsonl` (no hardcoded benchmark numbers). Re-run `python3 working/report/generate_charts.py` (or verify deterministic output to a temp dir / check `git status` if run in place — note `oo-checker` may NOT modify `working/report/`! So verify `generate_charts.py` by running it against a temp output directory if it supports `--output-dir`, OR inspect the script + run a dry/import check in `/tmp` without touching `working/report/`).
  2. **Visual inspection of all 5 PNG charts:** Open EVERY PNG (`chart-01` through `chart-05`) with `read_file` (`MediaResolution: "high"`). Check for:
     - Zero overlapping text, clipped labels, or colliding legends/annotations.
     - Legible font sizes at 1× desktop AND phone width, clear axes with units, clear color distinction.
     - Every plotted number and annotation matches the raw JSONL ground truth.
  3. **Factual, numeric & methodological audit of `benchmark-report-v1.md` and `README-v1.md`:**
     - Cross-check all numbers, speedups, counts, VRAM/RSS figures, and model sizes against `working/benchmarks/raw/*.jsonl` and `summary-*.json`. Zero invented or misattributed numbers.
     - Verify consistency between `benchmark-report-v1.md`, `README-v1.md`, and all 5 charts.
     - Verify all 4 methodological & hygiene requirements from `011`:
       - Zero MacBook serial numbers, Hardware UUIDs, Provisioning UDIDs, or local user home paths.
       - iPhone 15 reports BOTH Rep-1 cold TTFT and mean TTFT (explaining PocketPal prompt/KV-cache reuse), footnotes `repetitions: 1` on `SmolLM2-1.7B` and `Qwen3-4B`, and notes `SmolLM2` `file_size_bytes: 0`.
       - MacBook Air M2 states exact power states per model (`1.7B` & `8B` battery; `4B` battery → AC; `OLMoE` AC) and the `Qwen3-8B` stop after trial #22.
       - `OLMoE` `moe_full_gpu` CLI commands quote `-ngl all` (no `-ncmoe 0` flag).
     - Verify primary-source citations match `working/research/offload-taxonomy-v1.md` and separate facts from engineering recommendations.
     - Verify Quick Start CLI commands in `README-v1.md` and `benchmark-report-v1.md` match actual CLI subcommands/flags in `working/code/src/offload_optimiser/cli.py`.
  4. **Link & path audit:** Verify every local markdown/image link in `benchmark-report-v1.md` (relative to `working/report/`) and `README-v1.md` (relative to repo root) resolves to a real file on disk.
  5. State clearly anything that could *not* be checked (e.g., live GitHub web rendering).
- Rank any findings as **Must fix / Should fix / Small** with exact file path, line number, and owner (`oo-builder`).
- End `agy-kit/tasks/013-review-phase5-report-charts-readme.result.md` with:
  - `**Verdict:** PASS` (or `FAIL` — PASS means zero Must fix items remain)
  - `**Reviewed:**` exact paths reviewed (list every `.md`, `.png`, `.svg`, and `.py` file reviewed!)
  - If `PASS`, include `**Fingerprint:**` lines from `agy-kit/bin/kit-hash` for EVERY deliverable eligible for `outbox/`:
    - `working/report/benchmark-report-v1.md`
    - `working/report/README-v1.md`
    - All 5 `.png` files in `working/report/charts/v1/`
    - All 5 `.svg` files in `working/report/charts/v1/`

## Done when
- [ ] Independently inspected `working/report/` deliverables before reading `012-phase5-report-charts-readme.result.md`
- [ ] Visually inspected all 5 PNG charts via `read_file` at high resolution
- [ ] Audited `generate_charts.py`, `benchmark-report-v1.md`, and `README-v1.md` for factual accuracy, zero hardcoded/invented numbers, privacy hygiene, CLI accuracy, primary sources, and valid links
- [ ] Written `agy-kit/tasks/013-review-phase5-report-charts-readme.result.md` with verdict, reviewed paths, and `kit-hash` fingerprints (if PASS)
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead (`agy-kit/bin/kit-ping lead`)
