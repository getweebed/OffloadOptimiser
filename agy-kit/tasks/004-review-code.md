# 004 · Review core OffloadOptimiser code & tests

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-22 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Independently review the **OffloadOptimiser** codebase and automated test suite in `working/code/` against `agy-kit/PLAN.md`, `agy-kit/tasks/003-core-cli-optimizer.md`, `working/research/offload-taxonomy-v1.md`, `working/research/benchmark-plan-v1.md`, and your own Findings 1–4 from `002-review-research.result.md`.

## Inputs
- Deliverable to inspect FIRST (before reading `003-core-cli-optimizer.result.md`):
  - `working/code/pyproject.toml`
  - `working/code/src/offload_optimiser/` (all modules)
  - `working/code/tests/` (all test modules)
- Briefs & reference specs:
  - `agy-kit/PLAN.md`
  - `agy-kit/tasks/003-core-cli-optimizer.md`
  - `working/research/benchmark-plan-v1.md`
  - `agy-kit/tasks/002-review-research.result.md`
  - `agy-kit/tasks/003-core-cli-optimizer.result.md` (read AFTER forming your own independent view)

## Rules / limits
- You report findings and NEVER fix them yourself.
- **Check the real thing:**
  1. Run the full test suite yourself: `PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v`.
  2. Run live CLI commands (`profile`, `profile --json`, `optimize --dry-run` on a synthetic/mocked or missing path) and verify exit codes, error handling, and output format.
  3. Inspect the actual Python source code for real bugs, edge cases, security/subprocess issues, schema mismatches vs `benchmark-plan-v1.md`, or missed items from Findings 1–4 (`\.ffn_.*exps=CPU`, macOS AirLLM guard, runtime `--help` probing for `-lm` vs `--no-mmap`, Qwen3 `--reasoning off`).
  4. Verify zero invented benchmark numbers anywhere in code/tests (mocked test values must be clearly synthetic/labeled) and confirm lazy imports work cleanly when `torch`/`transformers`/`accelerate`/`bitsandbytes` are absent.
- Rank every finding as **Must fix / Should fix / Small** with exact file path, line number, and owner (`oo-builder`).
- End `agy-kit/tasks/004-review-code.result.md` with:
  - `**Verdict:** PASS` (or `FAIL` — PASS means zero Must fix items remain)
  - `**Reviewed:**` `working/code/pyproject.toml` (and key reviewed source paths)
  - If `PASS`, include `**Fingerprint:**` lines from `agy-kit/bin/kit-hash` for `working/code/pyproject.toml` and `working/code/src/offload_optimiser/cli.py`.

## Done when
- [ ] Independently inspected `working/code/` source and tests before reading `003-core-cli-optimizer.result.md`
- [ ] Executed the full test suite and live CLI smoke commands (`profile`, `--dry-run`, error cases) and cited exact outputs
- [ ] Audited all 4 research review notes (Findings 1–4), schema conformance, OOM/timeout handling, and lazy ML imports
- [ ] Written `agy-kit/tasks/004-review-code.result.md` with numbered findings, verdict, reviewed paths, and fingerprints (if PASS)
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead
