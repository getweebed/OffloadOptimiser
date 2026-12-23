# 008 · Phase 4b: MacBook Air M2 (8 GB) Run Kit & iPhone 15 Checklist

**Owner:** oo-builder
**From:** lead · **Date:** 2026-12-23 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Build the self-contained **MacBook Air M2 (8 GB)** automated benchmark kit and the **iPhone 15 (6 GB, A16 Bionic)** PocketPal AI manual benchmark checklist + strict schema-v1.0 JSONL importer so the user can run Phase 4b cleanly on both devices and commit/push the results back.

User's exact MacBook specs (verbatim):
> "Its a Macbook Air, M2, 8GB, running on Golden Gate 27.3"

## Inputs
- `agy-kit/PLAN.md` (Section 2 Scope & Section 5 What "checked" means)
- `working/research/benchmark-plan-v1.md` (MacBook 8 GB & iPhone 15 test matrices, Section 3 metrics, Section 4 schema v1.0, Section 5 optimizer pipeline)
- `working/research/offload-taxonomy-v1.md` (Apple Silicon Metal unified memory & mobile/iOS PocketPal AI notes)
- `working/benchmarks/run-linux-rtx5070.sh` (style/pattern reference for reproducible script)
- `working/code/` (check macOS / Apple Silicon Metal compatibility and existing manual-import support)

## Rules / limits
- You own `working/code/*`, `working/benchmarks/*`, and `working/report/*`. Do not touch `agy-kit/` files other than `STATUS.md`, `QUESTIONS.md`, and your own `008-phase4-macbook-iphone-kit.result.md`.
- Never invent benchmark numbers, model sizes, or SHA-256 hashes. Keep all unmeasured values clearly unmeasured / populated at runtime.
- Audit `working/code/` for macOS / Apple Silicon Metal compatibility (e.g., `profiler.py` unified memory / `sysctl` / `ru_maxrss` bytes vs KiB, `llamacpp.py` Metal flags / no `nvidia-smi` assumptions, `optimizer.py` Apple Silicon unified memory safety margin of ~1.5–2.0 GiB on 8 GB Mac, and existing manual import command). Fix any real macOS bugs found and add unit tests.
- Keep everything simple and zero-bloat. The user will `git pull` on their MacBook Air M2 (8 GB, macOS 27.3 Golden Gate) and run the script directly.

## Done when
- [ ] **macOS / Apple Silicon code audit complete:** any macOS-breaking bugs in `working/code/` fixed and covered by unit tests; full test suite passes (`pytest` / `unittest`) with 0 failures.
- [ ] **MacBook Air M2 (8 GB) automated run script:** `working/benchmarks/run-macbook-m2-8gb.sh` (`chmod +x`, passes `bash -n`, supports `--help`, `--dry-run`, and `--models <subset>`):
  - Checks/guides prerequisites (`llama-completion` / `brew install llama.cpp`, Python 3.11/3.12 venv + editable `offload-optimiser`, `huggingface_hub`).
  - Captures live hardware profile (`offload-opt profile --json > working/benchmarks/hardware-macbook-m2-8gb.json`) plus `system_profiler SPHardwareDataType` / `sw_vers` metadata.
  - Downloads the 4 ungated portfolio models (`Qwen3-1.7B` Q4_K_M, `Qwen3-4B` Q4_K_M, `Qwen3-8B` Q4_K_M, `OLMoE-1B-7B-0125-Instruct` Q4_K_M) into `working/benchmarks/models/` (gitignored) and writes exact download metadata (`repo_id`, filename, URL, byte size, SHA-256) to `working/benchmarks/models-manifest-macbook.json`.
  - Runs `offload-opt optimize` per model with crash-safe JSONL outputs in `working/benchmarks/raw/macbook-m2-8gb-<model>.jsonl`, with fanless M2 Air thermal cooldowns (e.g. 20–30 s between models) and AC/battery logging.
  - Runs `offload-opt analyze` to generate `working/benchmarks/summary-macbook-m2-8gb.md` and `.json`.
- [ ] **MacBook quickstart guide:** `working/benchmarks/macbook-m2-8gb-guide.md` with exact clone/pull, run, and git-push-back instructions (short, copy-pasteable).
- [ ] **iPhone 15 (6 GB, A16 Bionic) PocketPal AI checklist & importer:**
  - `working/benchmarks/iphone15-pocketpal-checklist.md` covering the 3+1 models (`Qwen3-1.7B` Q4_K_M, `SmolLM2-1.7B-Instruct` Q4_K_M, `Qwen3-4B` Q4_K_M stress test, optional `OLMoE-1B-7B-0125-Instruct` Q4_K_M), exact PocketPal AI settings to test (context length, KV cache quant, Metal offload, `mmap`), standardized prompt, cooldown & Jetsam/OOM recording instructions.
  - Ready-to-fill template (`working/benchmarks/iphone15-results-template.json`) + verified importer (either existing `offload-opt` CLI command or `working/benchmarks/import-iphone15.py`) tested with a dry-run/unit test confirming output passes `load_jsonl_records(..., strict=True)` schema v1.0 validation.
- [ ] Result written to `agy-kit/tasks/008-phase4-macbook-iphone-kit.result.md`, `done:` line added to `agy-kit/STATUS.md`, and lead pinged.

---

## Fix Round 1 (from `oo-checker` review `009-review-macbook-iphone-kit.result.md`)
Address all 5 findings cleanly in this quick fix pass, add unit tests for the code fixes, re-run the full test suite (both `.venv` and zero-dep system Python) + script checks, and append your Fix Round 1 summary to `agy-kit/tasks/008-phase4-macbook-iphone-kit.result.md`:

1. **[Must fix] Replace bare `offload-opt` in iPhone 15 checklist & template:**
   - Update `working/benchmarks/iphone15-pocketpal-checklist.md` (lines 110–126) and `working/benchmarks/iphone15-results-template.json` (line 7 `_instructions`) to use `./working/benchmarks/.venv/bin/offload-opt` directly (and note `PYTHONPATH=working/code/src python3 -m offload_optimiser` as the zero-dependency fallback if `.venv` isn't created yet).
2. **[Should fix] Guard macOS Bash 3.2 / `pipefail` edge cases in `working/benchmarks/run-macbook-m2-8gb.sh`:**
   - Guard `--models ""` before `read -r -a` / array expansion so stock macOS Bash 3.2 under `set -u` never throws `raw_list[@]: unbound variable` (lines 96–97).
   - Guard `pmset -g batt` in `log_power_state` (line 128) with `{ pmset -g batt 2>/dev/null || true; }` so a non-zero exit never aborts under `set -euo pipefail`.
3. **[Should fix] Reject unfilled `<fill...>` placeholders in `import_mobile_jsonl()` (`working/code/src/offload_optimiser/analyzer.py`):**
   - Reject angle-bracket `<fill...>` placeholder strings in `os_version` and `tool_version` (and reject `"status": "ok"` entries that have neither `tg_tps`/`tg_tps_samples` nor `pp_tps`/`pp_tps_samples`) with a clear `ValueError`, plus unit tests.
4. **[Small] Honor `--replace` in single-record CLI mode (`working/code/src/offload_optimiser/cli.py` line 250):**
   - When `args.replace` is set in single-record `import-mobile` mode, call `JsonlLogger(args.output).write_all_atomic([rec])` instead of `append(rec)`, plus a unit test.
5. **[Small] Safer unified-memory live MoE headroom fallback (`working/code/src/offload_optimiser/optimizer.py` line 673):**
   - When `peak_rss_mb` is `None` in `_stage2_llamacpp_moe()`, fall back to `self.model.file_size_bytes / (1024.0 * 1024.0)` instead of `0.0`.

