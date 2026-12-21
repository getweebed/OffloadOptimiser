# 002 · Review offload research (v1)

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-22 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Independently review `working/research/offload-taxonomy-v1.md` and `working/research/benchmark-plan-v1.md` against `agy-kit/PLAN.md` ("What checked means here") and the brief `agy-kit/tasks/001-offload-research.md`. Verify primary sources, flag accuracy, honesty of `[UNVERIFIED]` tags, and actionability for `oo-builder`.

## Inputs
- Deliverables to inspect FIRST (before reading the maker's result file):
  - `working/research/offload-taxonomy-v1.md`
  - `working/research/benchmark-plan-v1.md`
- Brief & standards:
  - `agy-kit/PLAN.md`
  - `agy-kit/tasks/001-offload-research.md`
  - `agy-kit/tasks/001-offload-research.result.md` (read AFTER forming your own independent view of the deliverables)

## Rules / limits
- You report findings and NEVER fix them yourself.
- **Check the real thing:** spot-check primary source URLs (via `jina` `read_url` or `search_web`) to verify that cited flags, APIs, and hardware claims actually match the sources—especially critical `llama.cpp` flags (`-ngl`, `-ot`, `--cpu-moe`/`--moe-cache-*`, `-ctk`/`-ctv`, `-fa`, `-fit`, `-lm`), `accelerate` / `bitsandbytes` APIs, and mobile/Apple Silicon claims.
- Check for any unverified claims, invented numbers, or outdated flags masquerading as verified facts.
- Check that the JSON schema, metrics, and search-space pruning strategy in `benchmark-plan-v1.md` are concrete and unambiguous for `oo-builder`.
- Rank every finding as **Must fix / Should fix / Small** with exact file, line number, and owner (`oo-researcher`).
- End `agy-kit/tasks/002-review-research.result.md` with:
  - `**Verdict:** PASS` (or `FAIL` — PASS means zero Must fix items remain)
  - `**Reviewed:**` exact paths (`working/research/offload-taxonomy-v1.md`, `working/research/benchmark-plan-v1.md`)
  - If `PASS`, one `**Fingerprint:**` line per file from `agy-kit/bin/kit-hash <file>`.

## Done when
- [ ] Independently inspected both research files before reading `001-offload-research.result.md`
- [ ] Spot-checked primary sources for key `llama.cpp`, `PyTorch/HF`, and Apple Silicon/iOS flags and claims
- [ ] Checked for invented numbers, missing `[UNVERIFIED]` tags, contradictions, or gaps blocking `oo-builder`
- [ ] Written `agy-kit/tasks/002-review-research.result.md` with numbered findings, verdict, reviewed paths, and fingerprints (if PASS)
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead
