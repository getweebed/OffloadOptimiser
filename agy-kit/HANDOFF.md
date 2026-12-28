# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-28`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`).
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):** PASSED & committed (`f8c6263`).
- **GitHub repo published:** `https://github.com/getweebed/OffloadOptimiser` (**PUBLIC**, default branch `main`, tracking `origin/main`, commit `c2fb9c5`).
- **Phase 4 (Real Hardware Benchmarks — `working/benchmarks/`):** **ALL 3 DEVICES PASSED & COMMITTED** (229 total runs, 184 `ok`, 0 schema errors):
  - **Linux PC (RTX 5070 12 GB + 32 GB RAM):** PASSED (`007`) & committed (`dd09a32`) — 137 trials across 5 models.
  - **MacBook Air M2 (8 GB, macOS 27.3):** PASSED (`011`) & committed (`2e73196`, redacted) — 86 trials across 4 models (`Qwen3-1.7B` 24.15 tok/s, `Qwen3-4B` 12.49 tok/s, `Qwen3-8B` 2.01 tok/s [10.1×], `OLMoE-1B-7B` 30.46 tok/s [6.1×]).
  - **iPhone 15 (6 GB, A16 Bionic, iOS 27.3.1, PocketPal v1.25.1):** PASSED (`011`) & committed (`2f21983`) — 6 core runs across 3 models (`Qwen3-1.7B` 35.09 tok/s Metal vs 24.46 CPU, `SmolLM2-1.7B` 34.20 tok/s, `Qwen3-4B` 14.99 tok/s).
- **Phase 5 (Charts, Technical Report & Portfolio README — `working/report/`, `outbox/`, root `README.md`):** **PASSED (`014`), COMMITTED (`c2fb9c5`), & PUBLISHED.**
- Running agent tabs: none (`oo-builder`, `oo-checker`, and `oo-researcher` all stopped).
- Background tasks to restart: none.
- Uncommitted files: none.

## Next
- **All planned phases (1–5) are complete!** Future optional ideas live in `agy-kit/PLAN.md` (Section 2: web UI, vLLM/ExLlamaV2/Ollama adapters, SBC runs, pip/Docker release).

## Open problems
- None.
