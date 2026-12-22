# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-23`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`):
  - `working/research/offload-taxonomy-v1.md` (`87892af7...`)
  - `working/research/benchmark-plan-v1.md` (`c0902f6a...`)
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):** **PASSED** (awaiting user OK to commit):
  - `003-core-cli-optimizer` (initial build + Fix Round 1 by `oo-builder`, 52/52 unit tests passing including `psutil=None`).
  - `005-review-code-r2` (`oo-checker`): **Verdict: PASS** — all 8 findings from `004-review-code.result.md` verified fixed with zero regressions (`pyproject.toml` `0f9fade3...`, `cli.py` `81771d6a...`).
- Running agent tabs: `oo-builder` (idle, Neon High), `oo-checker` (idle). `oo-researcher` stopped.
- Background tasks to restart: none.
- Uncommitted files: `working/code/` (Fix Round 1), `agy-kit/tasks/003-core-cli-optimizer.result.md`, `agy-kit/tasks/005-review-code-r2.md`, `agy-kit/tasks/005-review-code-r2.result.md`, `agy-kit/HANDOFF.md`, `agy-kit/STATUS.md`.

## Next
1. Get user OK to commit Phase 3 (plus optional per-role `--model` pinning in `kit-start` + `roles.json` if user wants it).
2. Start **Phase 4 (real hardware benchmarks)** on RTX 5070 PC, 8 GB MacBook, and iPhone 15 (check MacBook exact specs + set up Python 3.11/3.12 venv for PyTorch/HF on Linux PC alongside `llama-completion`).

## Open problems
- Confirm exact MacBook model/chip (user noted 8 GB RAM, M2 TBC) before Phase 4 MacBook runs.
- System Python on Linux PC is 3.14 without `torch`/`transformers`/`accelerate`/`bitsandbytes` yet; will need a Python venv (e.g. 3.11/3.12) for PyTorch/HF runs in Phase 4 (`llama-completion` build 13368 is already installed and ready).
