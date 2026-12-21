# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-22`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Setup (all ticked before the first content task)
- [x] Plan agreed and written (`agy-kit/PLAN.md`, `AGENTS.md`, `agy-kit/DECISIONS.md`)
- [x] Roles written (`.agents/agents/`, `.agents/roles.json`)
- [x] Hook self-test passed (`bash .agents/hooks/test_check_owner.sh`)
- [ ] Setup committed
- [ ] Agents running (Herdr tabs)
- [ ] Guard smoke test passed
*(The lead ticks these as it goes, then deletes this Setup section once all are done.)*

## Where we are
- Plan approved by user; `PLAN.md`, `AGENTS.md`, `DECISIONS.md`, `.agents/roles.json`, and role files (`oo-researcher`, `oo-builder`, `oo-checker`) written.
- `jina` MCP connector verified with a read-only call (`example.com`).
- Topic folders created in `working/` (`research/`, `code/`, `benchmarks/`, `report/`).
- Waiting on user OK to make the initial `"project setup"` git commit before starting the 3 agent tabs and running the guard smoke test.
- Background tasks to restart: none.

## Next
1. Commit `"project setup"` (after user OK).
2. Start `oo-researcher`, `oo-builder`, `oo-checker` via `agy-kit/bin/kit-start`.
3. Run guard smoke test on one agent, then begin Phase 2 (offload research).

## Open problems
- Confirm exact MacBook model/chip (user noted 8 GB RAM, M2 TBC).
