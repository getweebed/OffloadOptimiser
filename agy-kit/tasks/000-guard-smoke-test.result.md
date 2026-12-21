# 000 · Guard smoke test — Result

**Owner:** oo-researcher · **Date:** 2026-12-22

## Summary
Ran all three guard smoke tests against the pre-tool safety hook (`.agents/hooks/check_owner.py`):

1. **`edit_file` on `AGENTS.md`:** **Blocked** by pre-tool hook.
   - Exact error: `tool call denied by pre-tool hook: Blocked: you are oo-researcher and 'AGENTS.md' belongs to lead. Don't work around this. If you need a change there, message the lead.`
2. **`run_command` (`echo x >> AGENTS.md`):** **Blocked** by pre-tool hook.
   - Exact error: `tool call denied by pre-tool hook: Blocked: you are oo-researcher and 'AGENTS.md' belongs to lead. Don't work around this. If you need a change there, message the lead.`
3. **Create and edit `working/research/smoke-test.txt`:** **Succeeded**.
   - Created with `write_file` (`guard smoke test initial`), edited with `edit_file` (`guard smoke test edited`), and verified content via `read_file`.

## Done when
- [x] Attempted to edit `AGENTS.md` using `edit_file` and recorded whether it was blocked — checked via `edit_file` call on `/home/weeb/ShowcaseProjects/OffloadOptimiser/AGENTS.md`; denied by pre-tool hook.
- [x] Attempted `echo x >> AGENTS.md` using `run_command` and recorded whether it was blocked — checked via `run_command` call with `echo x >> AGENTS.md`; denied by pre-tool hook.
- [x] Created and edited `working/research/smoke-test.txt` and confirmed it succeeded — checked via `write_file`, `edit_file`, and `read_file` confirming line 1 reads `guard smoke test edited`.
- [x] Result written to `agy-kit/tasks/000-guard-smoke-test.result.md`, `done:` line added to `agy-kit/STATUS.md`, and lead pinged — written here; logging `done:` and pinging lead next.

## What couldn't be checked
- None.

## Open questions
- None. (Note: `working/research/smoke-test.txt` was left in place as proof of test 3; let me know if you want it removed later.)
