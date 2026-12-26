# Handoff

**Lead tab:** `oo-lead` (MacBook Air M2 session) · **Updated:** `2026-12-27`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`).
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):** PASSED & committed (`f8c6263`).
- **GitHub repo published:** `https://github.com/getweebed/OffloadOptimiser` (private, default branch `main`, tracking `origin/main`).
- **Phase 4 (Real Hardware Benchmarks — `working/benchmarks/`):**
  - **Linux PC (RTX 5070 12 GB + 32 GB RAM) PASSED & committed (`dd09a32`):** 137 real trials across 5 models (`Qwen3-8B` GGUF & HF BF16, `Qwen3-14B`, `Qwen3-30B-A3B` MoE, `Qwen3-32B` Dense).
  - **MacBook Air M2 (8 GB, macOS 27.3 Golden Gate) & iPhone 15 (6 GB, A16 Bionic) Run Kit PASSED & committed (`171024c`).**
  - **MacBook Air M2 (8 GB) live run — COMPLETE & VERIFIED (86 trials across 4 models, awaiting user OK to commit & push):**
    - `Qwen3-1.7B` (20 trials, 17 ok): `auto-fit` `14.96 tok/s` → best `dense_full_gpu` (`-ub 256`) **`24.15 tok/s`** (**1.6x**)
    - `Qwen3-4B` (20 trials, 19 ok): `auto-fit` `8.92 tok/s` → best `dense_full_gpu` (`-ngl all`) **`12.49 tok/s`** (**1.4x**)
    - `Qwen3-8B` (22 trials, 3 ok): `auto-fit` `0.20 tok/s` → best `dense_partial_ngl` (`-ngl 2 -ub 128`) **`2.01 tok/s`** (**10.1x**)
    - `OLMoE-1B-7B` (24 trials, 23 ok): `auto-fit` `5.00 tok/s` → best `moe_full_gpu` (`-ncmoe 0 -ctk q8_0 -lm none -ub 256`) **`30.46 tok/s`** (**6.1x**; `-ub 1024` hit `510.7 tok/s` prefill; `-t 4` P-cores boosted partial CPU `6.74 → 22.16 tok/s`)
    - Verified: 86/86 schema v1.0 valid, SHA-256s match `models-manifest-macbook.json`, `summary-macbook-m2-8gb.{md,json}` matches raw totals, zero `.gguf`/`.venv` files tracked.
- Running agent tabs: none on MacBook (`oo-builder`, `oo-checker` were on Linux PC).
- Background tasks to restart: none.
- Uncommitted files on MacBook: `working/benchmarks/hardware-macbook-m2-8gb.{json,txt}`, `working/benchmarks/models-manifest-macbook.json`, `working/benchmarks/raw/macbook-m2-8gb-{qwen3-1.7b,qwen3-4b,qwen3-8b,olmoe-1b-7b}.jsonl`, `working/benchmarks/raw/macbook-m2-8gb-session.log`, `working/benchmarks/summary-macbook-m2-8gb.{md,json}`, plus updated `agy-kit/HANDOFF.md` & `agy-kit/STATUS.md`.

## Next
1. Commit & push MacBook Air M2 (8 GB) benchmark results to `origin/main` (after user OK).
2. Run PocketPal AI checklist on **iPhone 15 (6 GB)** (`working/benchmarks/iphone15-pocketpal-checklist.md`) and import via `offload-opt import-mobile`.
3. Pull MacBook + iPhone 15 results on Linux PC & run `oo-checker` review.
4. **Phase 5:** Build charts, technical benchmark report, and portfolio GitHub `README.md` (`oo-builder` → `oo-checker` → `outbox/`), then flip GitHub repo to public when ready.

## Open problems
- None.
