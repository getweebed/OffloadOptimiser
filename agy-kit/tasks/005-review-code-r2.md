# 005 · Review core OffloadOptimiser code & tests (Round 2)

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-23 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Re-review `working/code/` after `oo-builder`'s Fix Round 1 to verify that all 5 Must-fix items and 3 Should-fix/Small items from `agy-kit/tasks/004-review-code.result.md` are genuinely fixed with zero regressions, and issue a fresh `PASS` or `FAIL` verdict.

## Inputs
- Deliverable to inspect FIRST (before reading `003-core-cli-optimizer.result.md` Fix Round 1):
  - `working/code/pyproject.toml`
  - `working/code/src/offload_optimiser/` (all modified modules)
  - `working/code/tests/` (all test modules)
- Reference specs & prior review:
  - `agy-kit/PLAN.md`
  - `agy-kit/tasks/003-core-cli-optimizer.md` (including Fix Round 1 checklist)
  - `agy-kit/tasks/004-review-code.result.md` (your prior 8 findings)
  - `working/research/benchmark-plan-v1.md`
  - `agy-kit/tasks/003-core-cli-optimizer.result.md` (read AFTER forming your own independent view)

## Rules / limits
- You report findings and NEVER fix them yourself.
- **Check the real thing:**
  1. Run the full test suite yourself: `PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v` (and re-run with `sys.modules["psutil"] = None` to confirm zero required third-party dependencies).
  2. Verify every single one of Findings 1–8 from `004-review-code.result.md` directly in the source code and with live CLI commands:
     - Finding 1: run the emitted `PyTorchHFBackend` `config.command` (`--payload-json`) live (must not fail with `EXIT=2: required --config`), and verify structured worker failures on `exit_code=1` are parsed before `classify_failure()`.
     - Finding 2: verify Stage 1–2 short probes (`n_prompt=128, reps=1`) never beat faster Stage 3 verification runs (`n_prompt=512, reps=3`) in `compute_pareto_summary()`, Stage 3 is not skipped when `n_prompt<=128`, and lowest-memory usable candidate is also verified.
     - Finding 3: verify `offload-opt profile` detects `llama-completion`, `--llama-cli auto` prefers `llama-completion` + `-no-cnv`, and modern `llama-cli` fallback TTFT is derived with a clear note.
     - Finding 4: verify `accelerate_gpu_cpu` vs `accelerate_disk` separation, AirLLM `bitsandbytes` check/fallback, and macOS MPS `max_memory` + input embedding device placement.
     - Finding 5: verify `--backend auto` routes `.gguf` to `llama.cpp` only and HF repos/dirs to `pytorch_hf` only, and nonexistent local paths fail fast with exit code `2` in `probe-model` and non-`--dry-run` `optimize`.
     - Finding 6: verify `analyze` and `import-mobile` exit cleanly (`EXIT=2`, no traceback) on missing/bad files and partition by `(device.id, model.filename)` (plus `--device`/`--model` flags).
     - Finding 7: verify stdlib macOS `ps -o rss= -p <pid>` fallback in `monitor.py`.
     - Finding 8: verify `detect_python_libs()` `pynvml` mapping and `disable_thinking` handling in `pytorch_worker.py`.
  3. Check for any regressions or new Must-fix bugs introduced during Fix Round 1.
- Rank any remaining or new findings as **Must fix / Should fix / Small** with exact file path, line number, and owner (`oo-builder`).
- End `agy-kit/tasks/005-review-code-r2.result.md` with:
  - `**Verdict:** PASS` (or `FAIL` — PASS means zero Must fix items remain)
  - `**Reviewed:**` exact paths reviewed
  - If `PASS`, include `**Fingerprint:**` lines from `agy-kit/bin/kit-hash` for `working/code/pyproject.toml` and `working/code/src/offload_optimiser/cli.py`.

## Done when
- [ ] Independently inspected modified source and test files in `working/code/` before reading Fix Round 1 summary in `003-core-cli-optimizer.result.md`
- [ ] Executed the full test suite (normal + `psutil=None`) and live CLI verification commands, citing exact outputs
- [ ] Verified all 8 findings (Findings 1–8) from `004-review-code.result.md` and checked for regressions
- [ ] Written `agy-kit/tasks/005-review-code-r2.result.md` with verdict, reviewed paths, and fingerprints (if PASS)
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead
