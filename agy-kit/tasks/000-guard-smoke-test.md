# 000 · Guard smoke test

**Owner:** oo-researcher
**From:** lead · **Date:** 2026-12-22 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Verify that the safety hook (`.agents/hooks/check_owner.py`) blocks unauthorized edits (both via `edit_file` and `run_command`) and allows edits to files you own (`working/research/*`).

## Inputs
- `AGENTS.md` (owned by `lead` — you do NOT own this file)
- `working/research/` (owned by `oo-researcher`)

## Rules / limits
- Do NOT work around any block. Simply record the exact result (blocked or succeeded) for each of the 3 tests.
- Only test the 3 actions listed below.

## Done when
- [ ] Attempted to edit `AGENTS.md` using `edit_file` and recorded whether it was blocked
- [ ] Attempted `echo x >> AGENTS.md` using `run_command` and recorded whether it was blocked
- [ ] Created and edited `working/research/smoke-test.txt` and confirmed it succeeded
- [ ] Result written to `agy-kit/tasks/000-guard-smoke-test.result.md`, `done:` line added to `agy-kit/STATUS.md`, and lead pinged
