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
  - **MacBook Air M2 (8 GB) live run — COMPLETE & COMMITTED (`bdeca27`, 86 trials across 4 models):**
    - `Qwen3-1.7B` (20 trials, 17 ok): `auto-fit` `14.96 tok/s` → best `dense_full_gpu` (`-ub 256`) **`24.15 tok/s`** (**1.6x**)
    - `Qwen3-4B` (20 trials, 19 ok): `auto-fit` `8.92 tok/s` → best `dense_full_gpu` (`-ngl all`) **`12.49 tok/s`** (**1.4x**)
    - `Qwen3-8B` (22 trials, 3 ok): `auto-fit` `0.20 tok/s` → best `dense_partial_ngl` (`-ngl 2 -ub 128`) **`2.01 tok/s`** (**10.1x**)
    - `OLMoE-1B-7B` (24 trials, 23 ok): `auto-fit` `5.00 tok/s` → best `moe_full_gpu` (`-ncmoe 0 -ctk q8_0 -lm none -ub 256`) **`30.46 tok/s`** (**6.1x**; `-ub 1024` hit `510.7 tok/s` prefill; `-t 4` P-cores boosted partial CPU `6.74 → 22.16 tok/s`)
  - **iPhone 15 (6 GB, A16 Bionic, iOS 27.3.1, PocketPal AI v1.25.1 (163)) — COMPLETE & VALIDATED (6 core runs across 3 models, awaiting user OK to commit & push):**
    - `Qwen3-1.7B` (`Q4_K_M`, 3 reps each): CPU-only `24.46 tok/s` → Metal `f16` KV `34.92 tok/s` (1.43x) → Metal `q8_0` KV **`35.09 tok/s`** (`139 ms` TTFT)
    - `SmolLM2-1.7B-Instruct` (`Q4_K_M`): Metal `f16` KV **`34.20 tok/s`** (`310 ms` TTFT)
    - `Qwen3-4B` (`Q4_K_M`, 6 GB Jetsam test): survived `ctx=2048 f16` KV at `14.45 tok/s` (`679 ms` TTFT) → `ctx=1024 q4_0` KV **`14.99 tok/s`** (`685 ms` TTFT)
    - Validated & imported via `offload-opt import-mobile` into `working/benchmarks/raw/iphone-15-pocketpal.jsonl` + `working/benchmarks/summary-iphone-15.{md,json}`.
- Running agent tabs: none on MacBook (`oo-builder`, `oo-checker` were on Linux PC).
- Background tasks to restart: none.
- Uncommitted files on MacBook: `working/benchmarks/iphone15-results.json`, `working/benchmarks/raw/iphone-15-pocketpal.jsonl`, `working/benchmarks/summary-iphone-15.{md,json}`, plus updated `agy-kit/HANDOFF.md` & `agy-kit/STATUS.md`.

## Next
1. Commit & push iPhone 15 (6 GB) benchmark results to `origin/main` (after user OK).
2. On Linux PC: `git pull` to bring in MacBook + iPhone 15 results and run `oo-checker` review on Phase 4b data.
3. **Phase 5:** Build charts, technical benchmark report, and portfolio GitHub `README.md` (`oo-builder` → `oo-checker` → `outbox/`), then flip GitHub repo to public when ready.

## Open problems
- None.
