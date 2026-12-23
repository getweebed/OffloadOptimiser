# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-23`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`).
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):** PASSED & committed (`f8c6263`).
- **GitHub repo published:** `https://github.com/getweebed/OffloadOptimiser` (private, default branch `main`, tracking `origin/main`).
- **Phase 4 (Real Hardware Benchmarks — `working/benchmarks/`):**
  - **Linux PC (RTX 5070 12 GB + 32 GB RAM) PASSED & committed (`dd09a32`):** 137 real trials across 5 models (`Qwen3-8B` GGUF & HF BF16, `Qwen3-14B`, `Qwen3-30B-A3B` MoE, `Qwen3-32B` Dense).
  - **MacBook Air M2 (8 GB, macOS 27.3 Golden Gate) & iPhone 15 (6 GB, A16 Bionic) Run Kit PASSED (`010-review-macbook-iphone-kit-r2`, awaiting user OK to commit & push):**
    - 6 macOS / Apple Silicon Metal & mobile-import fixes in `working/code/` (**61/61 unit tests passing** in both `.venv` and zero-dep system Python).
    - `working/benchmarks/run-macbook-m2-8gb.sh` + `working/benchmarks/macbook-m2-8gb-guide.md`
    - `working/benchmarks/iphone15-pocketpal-checklist.md` + `working/benchmarks/iphone15-results-template.json`
- Running agent tabs: `oo-builder` (`t3b`, idle), `oo-checker` (idle). `oo-researcher` stopped.
- Background tasks to restart: none.
- Uncommitted files: Phase 4b MacBook + iPhone 15 kit & macOS code fixes (ready to commit & push on user OK).

## Next
1. Commit & push the Phase 4b kit to `origin/main` (after user OK).
2. User clones/pulls on **MacBook Air M2 (8 GB)** and runs `./working/benchmarks/run-macbook-m2-8gb.sh`, plus runs PocketPal AI checklist on **iPhone 15 (6 GB)**.
3. Pull MacBook + iPhone 15 JSONL results back, verify with `oo-checker`.
4. **Phase 5:** Build charts, technical benchmark report, and portfolio GitHub `README.md` (`oo-builder` → `oo-checker` → `outbox/`), then flip GitHub repo to public when ready.

## Open problems
- None.
