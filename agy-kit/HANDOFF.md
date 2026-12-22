# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-23`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`):
  - `working/research/offload-taxonomy-v1.md` (`87892af7...`)
  - `working/research/benchmark-plan-v1.md` (`c0902f6a...`)
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):** **PASSED & committed (`f8c6263`)**, 52/52 tests passing. Per-role `--model` pinning committed (`7dcca76`).
- **Phase 4 (Real Hardware Benchmarks — `working/benchmarks/`):**
  - **Linux PC (RTX 5070 12 GB + 32 GB RAM) PASSED & committed:**
    - `006-phase4-linux-benchmarks` (`oo-builder`): 137 real trials across 5 models (`Qwen3-8B` GGUF & HF BF16, `Qwen3-14B`, `Qwen3-30B-A3B` MoE, `Qwen3-32B` Dense) + 4 live code fixes (55/55 unit tests passing).
    - `007-review-linux-benchmarks` (`oo-checker`, Gemini Neon High): **Verdict: PASS** — 137/137 strict JSONL valid, exact byte-for-byte `offload-opt analyze` match, 0/137 command mismatches, 4 Small notes saved for Phase 5 report precision.
  - **Remaining in Phase 4:** MacBook (8 GB RAM) & iPhone 15 (6 GB RAM) benchmark kit + runs.
- Running agent tabs: `oo-builder` (idle, Neon High), `oo-checker` (idle, Neon High). `oo-researcher` stopped.
- Background tasks to restart: none.
- Uncommitted files: none (clean working tree; weights in `working/benchmarks/models/`, venv in `working/benchmarks/.venv/`, and `*.egg-info/` are gitignored).

## Next
1. Confirm exact MacBook model/chip (e.g. M2 MacBook Air 8 GB) and have `oo-builder` generate the self-contained **MacBook run script + iPhone 15 (PocketPal AI) checklist**.
2. Run & import MacBook + iPhone 15 JSONL results into `working/benchmarks/raw/`, verify with `oo-checker`.
3. **Phase 5:** Build charts, technical benchmark report, and portfolio GitHub `README.md` (`oo-builder` → `oo-checker` → `outbox/`).

## Open problems
- Confirm exact MacBook model/chip (user noted 8 GB RAM, M2 TBC) before Phase 4 MacBook runs.
- System Python on Linux PC is 3.14 without `torch`/`transformers`/`accelerate`/`bitsandbytes` yet; will need a Python venv (e.g. 3.11/3.12) for PyTorch/HF runs in Phase 4 (`llama-completion` build 13368 is already installed and ready).
