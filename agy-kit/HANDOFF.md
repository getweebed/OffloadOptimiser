# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-28`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`).
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):** PASSED & committed (`f8c6263`).
- **GitHub repo published:** `https://github.com/getweebed/OffloadOptimiser` (private, default branch `main`, tracking `origin/main`).
- **Phase 4 (Real Hardware Benchmarks — `working/benchmarks/`):** **ALL 3 DEVICES PASSED & COMMITTED** (229 total runs, 184 `ok`, 0 schema errors):
  - **Linux PC (RTX 5070 12 GB + 32 GB RAM):** PASSED (`007`) & committed (`dd09a32`) — 137 trials across 5 models.
  - **MacBook Air M2 (8 GB, macOS 27.3):** PASSED (`011`) & committed (`2e73196`, redacted) — 86 trials across 4 models (`Qwen3-1.7B` 24.15 tok/s, `Qwen3-4B` 12.49 tok/s, `Qwen3-8B` 2.01 tok/s [10.1×], `OLMoE-1B-7B` 30.46 tok/s [6.1×]).
  - **iPhone 15 (6 GB, A16 Bionic, iOS 27.3.1, PocketPal v1.25.1):** PASSED (`011`) & committed (`2f21983`) — 6 core runs across 3 models (`Qwen3-1.7B` 35.09 tok/s Metal vs 24.46 CPU, `SmolLM2-1.7B` 34.20 tok/s, `Qwen3-4B` 14.99 tok/s).
- **Phase 5 (Charts, Technical Report & Portfolio README — `working/report/`, `outbox/`, root `README.md`):** **PASSED (`014-review-phase5-report-charts-readme-r2`), STAGED IN `outbox/`, & COMMITTED:**
  - `working/report/generate_charts.py` (zero-dependency dynamic SVG + high-DPI PNG generator, byte-for-byte deterministic across all 229 records)
  - 5 publication-grade charts in `working/report/charts/v1/` (`.svg` + `.png`) and `outbox/` (`.png`)
  - Technical benchmark report: `working/report/benchmark-report-v1.md` → `outbox/benchmark-report-v1.md`
  - Portfolio GitHub README: `working/report/README-v1.md` → `outbox/README-v1.md` & repo-root `README.md`
  - MacBook privacy redaction applied (`hardware-macbook-m2-8gb-{system.txt,json}`, `run-macbook-m2-8gb.sh`) with git history rewritten cleanly from the MacBook commit so zero Serial/UUID/UDID/home-path strings exist in repo history.
- Running agent tabs: `oo-builder` (idle), `oo-checker` (idle). `oo-researcher` stopped.
- Background tasks to restart: none.
- Uncommitted files: none (clean after Phase 5 commit & push).

## Next
1. User verifies the live GitHub repo (`https://github.com/getweebed/OffloadOptimiser`) rendering and flips it from **private** to **public** when ready.

## Open problems
- None.
