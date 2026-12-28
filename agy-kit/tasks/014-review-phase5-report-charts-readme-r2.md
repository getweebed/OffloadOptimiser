# 014 · Review Phase 5 Charts, Technical Report & Portfolio README (Round 2)

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-28 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Verify `oo-builder`'s Fix Round 1 changes addressing all 4 findings from `agy-kit/tasks/013-review-phase5-report-charts-readme.result.md` and confirm zero regressions across `working/report/`.

## Inputs
- Deliverables to re-check:
  - `working/report/generate_charts.py`
  - `working/report/charts/v1/chart-01-rtx5070-speedup-v1.{svg,png}`
  - `working/report/charts/v1/chart-02-rtx5070-pareto-v1.{svg,png}`
  - `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.{svg,png}`
  - `working/report/charts/v1/chart-04-iphone15-mobile-v1.{svg,png}`
  - `working/report/charts/v1/chart-05-cross-device-overview-v1.{svg,png}`
  - `working/report/benchmark-report-v1.md`
  - `working/report/README-v1.md`
- Reference:
  - `agy-kit/tasks/013-review-phase5-report-charts-readme.result.md`
  - `agy-kit/tasks/012-phase5-report-charts-readme.result.md` (Fix Round 1 section)
  - `working/benchmarks/raw/*.jsonl`

## Rules / limits
- Log `start: 014-review-phase5-report-charts-readme-r2` (exact task name) to `agy-kit/STATUS.md` when starting.
- You report findings and NEVER fix them yourself.
- **Check the real thing:**
  1. Verify all 3 Must-fix numbers in `working/report/benchmark-report-v1.md` (`11.84 tok/s` / `9.0×`, `5.61 s`, `36.91 ± 0.20` / `5.49 s`) plus the Should-fix binary GiB & KV-delta fixes (`15.5 GiB`, `4.2 GiB`, `-1.5%` to `-2.3%`, `5.52` → `5.54 tok/s`, and `18.40 GiB` consistency across `benchmark-report-v1.md` and `README-v1.md`).
  2. Visually inspect the updated PNGs (`chart-01`, `chart-02`, `chart-03`, `chart-05`) via `read_file` (`MediaResolution: "high"`) to confirm Chart 03 Panel A baseline vs. `Best:` separation, Chart 01 legend, Chart 02 `14B Best` leader line, and Chart 05 white text halos / zero overlap.
  3. Re-run `generate_charts.py` into `/tmp/oo-chart-check-r2` (without touching `working/report/`) and confirm byte-for-byte determinism (`sha256` match) against `working/report/charts/v1/` and dynamic metadata extraction.
  4. Re-check privacy hygiene (zero serials/UUIDs/home paths) and link resolution across `benchmark-report-v1.md` and `README-v1.md`.
- End `agy-kit/tasks/014-review-phase5-report-charts-readme-r2.result.md` with:
  - `**Verdict:** PASS` (or `FAIL`)
  - `**Reviewed:**` exact paths reviewed (every `.md`, `.png`, `.svg`, and `.py` file!)
  - If `PASS`, include `**Fingerprint:**` lines from `agy-kit/bin/kit-hash` for EVERY deliverable eligible for `outbox/`:
    - `working/report/benchmark-report-v1.md`
    - `working/report/README-v1.md`
    - All 5 `.png` files in `working/report/charts/v1/`
    - All 5 `.svg` files in `working/report/charts/v1/`

## Done when
- [ ] Logged `start: 014-review-phase5-report-charts-readme-r2` to `agy-kit/STATUS.md`
- [ ] Verified all 4 Fix Round 1 items and visually inspected updated PNGs
- [ ] Confirmed byte-for-byte chart determinism into `/tmp` and zero regressions
- [ ] Written `agy-kit/tasks/014-review-phase5-report-charts-readme-r2.result.md` with verdict, reviewed paths, and all `kit-hash` fingerprints (if PASS)
- [ ] Logged `done: 014-review-phase5-report-charts-readme-r2 (<verdict>)` to `agy-kit/STATUS.md` and pinged lead
