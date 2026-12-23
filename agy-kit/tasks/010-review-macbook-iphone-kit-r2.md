# 010 · Re-Review (Round 2): MacBook Air M2 (8 GB) Run Kit & iPhone 15 Checklist

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-23 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Verify all 5 fixes from `009-review-macbook-iphone-kit.result.md` applied by `oo-builder` in Fix Round 1 (`008-phase4-macbook-iphone-kit.result.md`), confirm zero regressions, and issue a final PASS/FAIL verdict.

## Inputs
- `agy-kit/tasks/009-review-macbook-iphone-kit.result.md` (your Round 1 findings)
- `agy-kit/tasks/008-phase4-macbook-iphone-kit.result.md` (Fix Round 1 section)
- Modified files in `working/code/` and `working/benchmarks/`

## Rules / limits
- Checker only — do not edit project files except `agy-kit/STATUS.md`, `agy-kit/QUESTIONS.md`, and `agy-kit/tasks/010-review-macbook-iphone-kit-r2.result.md`.
- Re-run tests and live CLI/script checks directly.

## Done when
- [ ] All 5 findings from `009` verified fixed (Must fix #1, Should fix #2 & #3, Small #4 & #5).
- [ ] Full unit test suite re-run in both `working/benchmarks/.venv/bin/python` and zero-dep system `python3` (report exact counts).
- [ ] `bash -n`, `--help`, `--dry-run`, `--models ""`, and `import-mobile` (both `./working/benchmarks/.venv/bin/offload-opt` and `PYTHONPATH=working/code/src python3 -m offload_optimiser`) verified.
- [ ] Clear `**Verdict:** PASS` or `**Verdict:** FAIL` written to `agy-kit/tasks/010-review-macbook-iphone-kit-r2.result.md`, `done:` logged in `agy-kit/STATUS.md`, and lead pinged.
