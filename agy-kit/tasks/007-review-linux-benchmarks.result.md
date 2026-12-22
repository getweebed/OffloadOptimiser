# 007 · Review Phase 4 Linux PC Benchmarks & Live Code Fixes — Result

**Reviewer:** `oo-checker`  
**Date:** 2026-12-23  
**Scope:** Independent audit of `working/benchmarks/` Phase 4 Linux PC deliverables (RTX 5070 12 GB + 32 GB RAM) and `working/code/` live fixes (`git diff f8c6263 -- working/code/`), performed before reading `agy-kit/tasks/006-phase4-linux-benchmarks.result.md`.

---

## 1. Verification Evidence (Passed Checks)

1. **Strict Schema v1.0 Validation & Metric Audit (`working/benchmarks/raw/*.jsonl`):**
   - Ran `load_jsonl_records(path, strict=True)` across all 5 raw JSONL files using `working/benchmarks/.venv/bin/python`: **137/137 records valid** (`116 ok`, `18 oom_vram`, `3 error`):
     - `linux-rtx5070-qwen3-8b-gguf.jsonl`: `24` records (`ok: 24`)
     - `linux-rtx5070-qwen3-8b-hf.jsonl`: `12` records (`ok: 11`, `oom_vram: 1`)
     - `linux-rtx5070-qwen3-14b-gguf.jsonl`: `24` records (`ok: 24`)
     - `linux-rtx5070-qwen3-30b-a3b-gguf.jsonl`: `36` records (`ok: 29`, `oom_vram: 6`, `error: 1`)
     - `linux-rtx5070-qwen3-32b-gguf.jsonl`: `41` records (`ok: 28`, `oom_vram: 11`, `error: 2`)
   - All `116` `ok` records have non-null, non-NaN `pp_tps_mean`, `tg_tps_mean`, `ttft_ms_mean`, `load_time_s`, `peak_vram_mb`, and `peak_rss_mb`.
   - Verified `statistics.mean(*_samples)` matches recorded `*_mean` within `0.05` and sample list lengths match `workload.repetitions` across all `116` `ok` records.
   - Inspected all `21` non-`ok` records: all `18` `oom_vram` records are genuine CUDA allocation / `bnb_8bit` GPU RAM limits, and all `3` `error` records are Stage 3 `-fa off` trials combined with `-ctk q4_0 -ctv q4_0` (where `llama.cpp` rejects quantized V-cache without Flash Attention).

2. **Independent `offload-opt analyze` Reproduction:**
   - Re-ran `working/benchmarks/.venv/bin/offload-opt analyze` on the 5 raw JSONL files with `--format markdown --all-runs` and `--format json` and compared against disk:
     - `working/benchmarks/summary-linux-rtx5070.md`: **exact byte-for-byte match** (`160,216` bytes).
     - `working/benchmarks/summary-linux-rtx5070.json`: **exact byte-for-byte match** (`98,212` bytes).
   - Cross-checked every row of Table 2.1 in `006-phase4-linux-benchmarks.result.md` against `summary-linux-rtx5070.json`: all 13 rows match to the exact 2 decimal places for decode/stddev, prefill, TTFT, total/process VRAM, RSS, strategy, and flags.

3. **Model Manifest, Disk Files & Hardware Profile:**
   - Verified `working/benchmarks/models-manifest.json` against `working/benchmarks/models/`:
     - Exact byte-size matches on all 4 GGUF files (`5,027,783,488`, `9,001,752,960`, `19,762,149,024`, `18,556,685,824`), valid `b'GGUF'` magic headers, and `probe_model` architecture/layer/expert counts (`36`, `40`, `64`, `48/128`).
     - Exact byte-size matches on all 5 `Qwen3-8B-HF` safetensors shards (`16,381,516,776` bytes sum; `16,397,461,266` top-level repo bytes excluding `.cache/`).
     - Live SHA-256 spot check of `Qwen3-8B-Q4_K_M.gguf` matched both manifest and JSONL: `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. Manifest SHA-256s match JSONL `model.sha256` across all 4 GGUFs.
   - Verified `working/benchmarks/hardware-linux-rtx5070.json`: honestly reports `NVIDIA GeForce RTX 5070` (`vram_total_mb: 12227`, `vram_free_mb: 10793`, `vram_used_mb: 1033`), consistent with desktop VRAM overhead observed in raw JSONL (`peak_vram_mb - peak_vram_process_mb` medians `1,062–1,265 MiB`).
   - Verified `.gitignore` ignores `working/benchmarks/models/`, `working/benchmarks/.venv/`, and `*.egg-info/` via `git check-ignore -v`. Verified installed `.venv` package versions (`torch==2.11.0+cu128`, `transformers==5.27.1`, `accelerate==1.16.0`, `bitsandbytes==0.51.0`, `huggingface_hub==2.8.0`, `psutil==7.2.2`, `airllm==4.0.1`).

4. **Reproducible Runner Script (`working/benchmarks/run-linux-rtx5070.sh`):**
   - `bash -n working/benchmarks/run-linux-rtx5070.sh` passed (`exit 0`), executable bit set, `--help` prints clean usage.
   - Uses dynamic `REPO_ROOT`, pinned exact HF commit SHAs matching `models-manifest.json`, verified `offload-opt profile --device-id` and `optimize`/`analyze` flags, and `--fresh` flag to clear raw logs before re-runs. No hardcoded broken paths.

5. **Live Code Fixes (`git diff f8c6263 -- working/code/`) & Full Test Suite:**
   - Audited all 4 live fixes (`backends/base.py` + `pytorch_worker.py` `bnb_8bit` `oom_vram` classification; `gguf_probe.py` `filename=model_dir.name`; `optimizer.py` dense `-ngl all` + safe binary-search bounds; `optimizer.py` `--moe-cache-mib` desktop-aware VRAM headroom) and their regression tests. All 4 fixes are clean, minimal, and technically sound.
   - Ran full test suite from `working/code` (`unittest discover -s tests -t . -v`):
     - System `python3` (3.14): **55/55 passed (`2.265s`)**, 0 failures.
     - `working/benchmarks/.venv/bin/python` (3.12.13): **55/55 passed (`4.008s`)**, 0 failures.

6. **Recorded `config.command` Spot-Check & Full Alignment Audit:**
   - Parsed `config.command` via `shlex.split` across all **137/137** records and verified parameter↔CLI-flag / `--payload-json` alignment: **0 mismatches**.
   - Manually inspected `llama.cpp` MoE winner (`20261222t184124870553z-linux-rtx5070-qwen3-30b-a3b-q4_k_m-llama-cpp-r2-kv-promo-ncmoe22`) and `pytorch_hf` runs (`airllm-4bit`, `bnb_4bit` `r1-verify`): commands are well-formed and match recorded strategy, params, workload, and metrics.

---

## 2. Findings

Zero **Must fix** or **Should fix** issues found. Four **Small** polish/precision notes logged for Phase 5 report drafting and optional future code hygiene:

1. **1 MiB typo in `.result.md` prose** (`agy-kit/tasks/006-phase4-linux-benchmarks.result.md:12`, **Small**, `oo-builder`):
   - Text states `hardware-linux-rtx5070.json` captured `10,794 MiB` free, whereas `working/benchmarks/hardware-linux-rtx5070.json:20` records `"vram_free_mb": 10793`. (The JSON deliverable itself is accurate; use `10,793 MiB` in the Phase 5 report.)
2. **Cross-strategy comparison in `.result.md` `-lm` highlight** (`agy-kit/tasks/006-phase4-linux-benchmarks.result.md:57`, **Small**, `oo-builder`):
   - Cites `+11.4%` (`59.87 → 66.69 tok/s`) on `Qwen3-14B` for `-lm mlock/none` vs. `-lm mmap`, which compares `dense_full_gpu` (`r1-verify-base`, `59.87`) against `llamacpp_auto_fit` (`r2-lm-mlock`, `66.69`). Same-strategy gains are `+9.8%` (`59.87 → 65.75`, `dense_full_gpu` `-lm none`), `+9.4%` (`59.87 → 65.51`, `dense_full_gpu` `-lm mlock`), and `+7.6%` (`61.98 → 66.69`, `llamacpp_auto_fit` `-lm mlock`). Keep Phase 5 report comparisons strictly within-strategy.
3. **Predictable `-fa off` + quantized V-cache errors in Stage 3** (`working/code/src/offload_optimiser/optimizer.py:793-806`, **Small**, `oo-builder`):
   - Stage 3 Step 2 tests `-fa off` even when Step 1 already selected `cache_type_v != "f16"`, causing `llama.cpp` to reject context creation (`3` benign `error` records across `30B-A3B` line 28 and `32B` lines 21 & 33). Skipping `-fa off` when `cache_type_v != "f16"` would avoid wasted failed probes in future runs.
4. **Total vs. process VRAM display in `analyzer.py` Markdown summary** (`working/code/src/offload_optimiser/analyzer.py:24-26`, **Small**, `oo-builder`):
   - `effective_memory_mb()` ranks `lowest_memory` by `peak_vram_process_mb` (good—filters desktop VRAM jitter), while `summary-linux-rtx5070.md` prints total `peak_vram_mb`. On `Qwen3-32B`, `llamacpp_auto_fit` (`11,291` total / `9,702` proc) thus wins `lowest_memory` over `r2-kv-q4_0` (`11,067` total / `9,940` proc). Showing both total and process VRAM in Phase 5 report tables (as in `006` Table 2.1) avoids reader confusion.

---

## 3. What Could Not Be Checked

- **Live GPU re-execution & monolithic `run-linux-rtx5070.sh` run:** Did not re-run the multi-hour GPU benchmark suite (CUDA `/dev/nvidia*` is also hidden inside the checker sandbox, and re-running would mutate raw logs). Verified via `bash -n`, `--help`, exact CLI flag/argument checks, and exact `offload-opt analyze` reproduction.
- **Full SHA-256 recomputation for the other 3 GGUF files:** Verified exact live SHA-256 on `Qwen3-8B-Q4_K_M.gguf` (4.68 GiB); did not re-hash the remaining 9–18.4 GiB GGUF files from disk (verified exact byte sizes, `b'GGUF'` magic headers, `probe_model` metadata, and manifest↔JSONL SHA-256 equality across all 4 GGUFs).
- **MacBook (8 GB M2) & iPhone 15 (6 GB A16) benchmarks:** Explicitly deferred by user decision until after Linux PC results.

---

**Verdict:** PASS
**Reviewed:** `working/benchmarks/hardware-linux-rtx5070.json`, `working/benchmarks/models-manifest.json`, `working/benchmarks/summary-linux-rtx5070.md`, `working/benchmarks/summary-linux-rtx5070.json`, `working/benchmarks/run-linux-rtx5070.sh`, `working/benchmarks/raw/linux-rtx5070-qwen3-8b-gguf.jsonl`, `working/benchmarks/raw/linux-rtx5070-qwen3-8b-hf.jsonl`, `working/benchmarks/raw/linux-rtx5070-qwen3-14b-gguf.jsonl`, `working/benchmarks/raw/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl`, `working/benchmarks/raw/linux-rtx5070-qwen3-32b-gguf.jsonl`
**Fingerprint:** 0a92249fcae6a2dd12686f7d7deb4e54e29eef33cc3be7ffe0f5083430689107  working/benchmarks/hardware-linux-rtx5070.json
**Fingerprint:** 9dc90ad1293a21807c613a6b891d78ad290e8d26d837926d50812baeb2c38df3  working/benchmarks/models-manifest.json
**Fingerprint:** dbae941693e8e4c81e276d396442a8a724035aaa904075057822d4cb29ee0cf6  working/benchmarks/summary-linux-rtx5070.md
**Fingerprint:** 505829d8380520a792f8073ff261fd6c6da81fa5ae8a405343643936a4c0b685  working/benchmarks/summary-linux-rtx5070.json
**Fingerprint:** 5fe525c38eb4152fcb88db8c8ebf9c3142b1ae3077f5dcbd66aeb32308038eb5  working/benchmarks/run-linux-rtx5070.sh
**Fingerprint:** 1c94be776a2b9164cd67a1218d20f7efc80bdf9afa3fb0dcf95cae3fd8b67e16  working/benchmarks/raw/linux-rtx5070-qwen3-8b-gguf.jsonl
**Fingerprint:** ec7e846269c38da068be2e0d00add10af93dd7e1114e67873bc308ced375d50a  working/benchmarks/raw/linux-rtx5070-qwen3-8b-hf.jsonl
**Fingerprint:** 7105b1ca719e3903dee3201df65aaac08ad97587811cf5fcb23a7828373ded22  working/benchmarks/raw/linux-rtx5070-qwen3-14b-gguf.jsonl
**Fingerprint:** e7ed3a5bcf87d2670cf220cbc728dca18b4463fa3ff7f42848cafe20b13c1cb8  working/benchmarks/raw/linux-rtx5070-qwen3-30b-a3b-gguf.jsonl
**Fingerprint:** 5b78d25fcb4a5d4854f2578a506ad20e22c171b3ae98cdea95f6ec234bd8dd3f  working/benchmarks/raw/linux-rtx5070-qwen3-32b-gguf.jsonl
