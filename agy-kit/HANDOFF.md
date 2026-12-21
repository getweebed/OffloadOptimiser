# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-22`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- **Phase 1 (Setup & guard smoke test):** Done (committed `d1000ab`).
- **Phase 2 (Offload Research):** PASSED & committed (`21b8a76`):
  - `working/research/offload-taxonomy-v1.md` (`87892af7...`)
  - `working/research/benchmark-plan-v1.md` (`c0902f6a...`)
- **Phase 3 (Core CLI, profiler, backends & optimizer — `working/code/`):**
  - Initial build completed by `oo-builder` (`003-core-cli-optimizer.result.md`, 35/35 unit tests passing, live `profile` verified on RTX 5070 PC with `/usr/sbin/llama-cli` & `/usr/sbin/llama-completion` build 13368).
  - Reviewed by `oo-checker` (`004-review-code.result.md`): **Verdict: FAIL** with 5 Must-fix items + 3 Should-fix/Small items.
  - **Paused mid-Fix Round 1** (user asked to pause to preserve usage quota):
    - Fix Round 1 checklist is already appended to `agy-kit/tasks/003-core-cli-optimizer.md`.
    - `oo-builder` was stopped (`hc kill oo-builder`) mid-turn; `oo-researcher` (`t2v`) and `oo-checker` (`t2x`) are idle.
    - Background `kit-wait` task was cancelled.
    - Note: `working/code/` may have partial Fix Round 1 edits from `oo-builder` before it was stopped — when resuming, run tests/inspect `working/code/` and have `oo-builder` complete all Fix Round 1 checkboxes in `003-core-cli-optimizer.md`.
- Background tasks to restart: none.
- Uncommitted files: `working/code/`, `agy-kit/tasks/003-*`, `agy-kit/tasks/004-*`, `agy-kit/HANDOFF.md`, `agy-kit/STATUS.md`.

## Next
1. Restart `oo-builder` (`agy-kit/bin/kit-start oo-builder`) and remind user to set `/model` to Neon (High) if needed.
2. Dispatch Fix Round 1 of `003-core-cli-optimizer` (`agy-kit/bin/kit-task oo-builder 003-core-cli-optimizer`) to finish all 5 Must-fix + 3 Should-fix/Small items from `004-review-code.result.md` and run the full test suite.
3. Re-run `oo-checker` (`005-review-code-r2`) until `PASS`.
4. Commit Phase 3 (with user OK), then start **Phase 4 (real hardware benchmarks)** on RTX 5070 PC, 8 GB MacBook, and iPhone 15.

## Open problems
- Confirm exact MacBook model/chip (user noted 8 GB RAM, M2 TBC) before Phase 4 MacBook runs.
- System Python on Linux PC is 3.14 without `torch`/`transformers`/`accelerate`/`bitsandbytes` yet; will need a Python venv (e.g. 3.11/3.12) for PyTorch/HF runs in Phase 4 (`llama-completion` build 13368 is already installed and ready).
