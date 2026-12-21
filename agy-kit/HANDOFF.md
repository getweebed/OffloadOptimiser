# Handoff

**Lead tab:** `oo-lead` (Herdr address `t2n`) · **Updated:** `2026-12-22`
*(New lead session? Check `hc ls`, update the lead tab/address above if it changed, and read Where we are + Next.)*

## Where we are
- Setup complete! Initial commit `d1000ab` made, all 3 agents running, guard smoke test passed.
- **Phase 2 (Offload Research) PASSED** (`002-review-research.result.md`, `Verdict: PASS`, zero Must-fix items):
  - `working/research/offload-taxonomy-v1.md` (`87892af7...`)
  - `working/research/benchmark-plan-v1.md` (`c0902f6a...`)
  - Key checker implementation notes to pass to `oo-builder`: probe `llama-cli --help` at runtime (`-lm` vs `--no-mmap`), use `-cmoe`/`-ncmoe` or `\.ffn_.*exps=CPU`, pass `--reasoning off` on Qwen3 for consistent TTFT, and keep AirLLM Linux-only for Qwen3.
- Note: fixed role frontmatter (removed `call_mcp_tool`) + Phase 2 research files not yet committed (wait for user OK before committing).
- Background tasks to restart: none.

## Next
1. Get user OK to kick off **Phase 3 (`003-core-cli-optimizer`)** with `oo-builder`: build the OffloadOptimiser CLI, hardware profiler, `llama.cpp` & `PyTorch/HF` backend adapters, 4-stage pruned auto-optimizer, JSONL logger, and automated unit/integration test suite in `working/code/`.
2. Route Phase 3 code & tests to `oo-checker` for independent review & test execution.

## Open problems
- Confirm exact MacBook model/chip (user noted 8 GB RAM, M2 TBC).
