# 011 · Review Result: Phase 4b MacBook Air M2 (8 GB) & iPhone 15 (6 GB) Benchmark Results

**Reviewer:** `oo-checker` · **Date:** 2026-12-28 · **Brief:** `agy-kit/tasks/011-review-phase4b-benchmarks.md`

## Independent Verification Summary

All Phase 4b MacBook Air M2 (8 GB) (`bdeca27`) and iPhone 15 (6 GB) (`f462b92`) benchmark deliverables were audited independently against `agy-kit/PLAN.md`, `working/research/benchmark-plan-v1.md`, `working/benchmarks/macbook-m2-8gb-guide.md`, and `working/benchmarks/iphone15-pocketpal-checklist.md`.

### Passed Checks (with proof)

1. **Strict Schema v1.0 Validation & Metric Integrity (`load_jsonl_records(..., strict=True)`):**
   - Passed with **0 errors**, **0 duplicate `run_id`s** (229 unique across all 10 raw JSONL files), **0 NaN/Inf values**, and **0 mean/stddev sample arithmetic discrepancies**.
   - **MacBook Air M2 (8 GB) — 86 total runs (62 `ok`, 19 `timeout`, 4 `error`, 1 `oom_vram`):**
     - `working/benchmarks/raw/macbook-m2-8gb-qwen3-1.7b.jsonl`: 20 runs (`ok`: 17, `timeout`: 1, `error`: 2)
     - `working/benchmarks/raw/macbook-m2-8gb-qwen3-4b.jsonl`: 20 runs (`ok`: 19, `error`: 1)
     - `working/benchmarks/raw/macbook-m2-8gb-qwen3-8b.jsonl`: 22 runs (`ok`: 3, `timeout`: 18, `oom_vram`: 1 — real Metal OOM `kIOGPUCommandBufferCallbackErrorOutOfMemory`)
     - `working/benchmarks/raw/macbook-m2-8gb-olmoe-1b-7b.jsonl`: 24 runs (`ok`: 23, `error`: 1)
     - All 62 `ok` records have non-null positive `tg_tps_mean`, `pp_tps_mean`, `ttft_ms_mean`, `peak_rss_mb`, `load_time_s`, and `swap_used_delta_mb`, and honest `null` for `peak_vram_mb`, `peak_vram_process_mb`, and `disk_read_mb` (unified memory / macOS).
     - All 4 `error` records (`qwen3-1.7b` #6 `r1-fa-off`, #14 `r2-fa-off`; `qwen3-4b` #14 `r2-fa-off`; `olmoe-1b-7b` #10 `r1-fa-off`) are genuine `llama.cpp` rejections (`unable to create context`) when combining quantized V cache (`q8_0`/`q4_0`) with `-fa off`. The two `-fa off` runs with `f16` KV cache (`qwen3-4b` #6, `olmoe-1b-7b` #18) both succeeded.
   - **iPhone 15 (6 GB, A16 Bionic) — 6 total runs (6 `ok`; 2 optional runs in `iphone15-results.json` honestly marked `"skip"`):**
     - `working/benchmarks/raw/iphone-15-pocketpal.jsonl`: 6 runs (`ok`: 6).
     - All 6 `ok` records have non-null positive `tg_tps_mean` and `ttft_ms_mean`, and honest `null` for `pp_tps_mean`, `load_time_s`, `peak_vram_mb`, `peak_vram_process_mb`, `peak_rss_mb`, `swap_used_delta_mb`, and `disk_read_mb`.

2. **Exact Reproduction of `offload-opt analyze` Summaries:**
   - Independently re-ran `PYTHONPATH=working/code/src python3 -m offload_optimiser analyze` against the 4 MacBook JSONL files (`--format markdown --all-runs` and `--format json`) and diffed via `diff -u`:
     - `working/benchmarks/summary-macbook-m2-8gb.md`: **EXACT MATCH (0-byte diff)**
     - `working/benchmarks/summary-macbook-m2-8gb.json`: **EXACT MATCH (0-byte diff)**
   - Independently re-ran against `working/benchmarks/raw/iphone-15-pocketpal.jsonl` and diffed via `diff -u`:
     - `working/benchmarks/summary-iphone-15.md`: **EXACT MATCH (0-byte diff)**
     - `working/benchmarks/summary-iphone-15.json`: **EXACT MATCH (0-byte diff)**

3. **Exact Reproduction of `offload-opt import-mobile`:**
   - Independently re-ran `PYTHONPATH=working/code/src python3 -m offload_optimiser import-mobile --from-json working/benchmarks/iphone15-results.json --output /tmp/check-iphone15.jsonl --replace`: exited 0 (`Replaced 6 validated mobile record(s)`), zero placeholder/validation errors.
   - Deep field-by-field comparison against `working/benchmarks/raw/iphone-15-pocketpal.jsonl` (ignoring only regenerated `timestamp_utc` and the timestamp prefix of `run_id`): **all 6 records matched identically**.

4. **Hardware Profile, Model Manifest & Session Log Audit:**
   - `working/benchmarks/hardware-macbook-m2-8gb.json` vs `working/benchmarks/hardware-macbook-m2-8gb-system.txt`: 100% consistent on OS (`macOS 27.3`), arch (`arm64`), CPU (`Apple M2`, 8 physical / 8 logical cores: 4P+4E), RAM (`8192` MiB = `8589934592` B), swap (`4096` MiB total, `2521` MiB used), power (`ac`), unified Metal GPU (`8192` MiB, `unified_memory: true`), and `llama.cpp` version (`version: 1.2.0 (build 13368, commit 7b923e60a)` — same build 13368 as Linux PC).
   - `working/benchmarks/models-manifest-macbook.json`: all 4 models have exact `repo_id`, 40-char `repo_commit_sha`, `download_url`, `size_bytes`, exact `size_gib` (`round(size_bytes / 1024**3, 3)`), and 64-char `sha256`. Every field matches the `model` block across all 86 MacBook JSONL records, and `Qwen3-8B-Q4_K_M.gguf` (`7c41481f...`, `5027783488` B, `sha256=d98cdcbd...`) matches Linux `working/benchmarks/models-manifest.json` identically.

5. **Full Audit of `config.command` vs `config.strategy` & `config.params` (All 86 MacBook Records):**
   - Parsed every CLI flag across all 86 MacBook records with `shlex.split` and verified executable path (`/opt/homebrew/bin/llama-completion`), `-m`, `-c`, `-n`, `-fit`, `-ngl`, `-cmoe`, `-ncmoe`, `-ncffn`, `-ctk`, `-ctv`, `-fa`, `-lm`, `-b`, `-ub`, and `-t` against `config.params` and `config.strategy`.
   - Headline winners verified:
     - `Qwen3-1.7B` fastest decode (`r1-ub256`): `dense_full_gpu`, `-fit off -ngl all -ctk q8_0 -ctv q8_0 -fa on -lm mmap -c 4096 -b 2048 -ub 256 -t 8 -n 128` -> **24.15 tok/s** decode, **301.01 tok/s** prefill, 1621.88 MiB RSS.
     - `Qwen3-4B` fastest decode (`r1-verify-base`): `dense_full_gpu`, `-fit off -ngl all -ctk f16 -ctv f16 -fa on -lm mmap -c 4096 -b 2048 -ub 512 -t 8 -n 128` -> **11.91 tok/s** decode, **142.49 tok/s** prefill, 3122.89 MiB RSS.
     - `Qwen3-8B` winner (`r1-ub128`): `dense_partial_ngl`, `-fit off -ngl 2 -ctk f16 -ctv f16 -fa on -lm mmap -c 4096 -b 2048 -ub 128 -t 8 -n 128` -> **2.01 tok/s** (`[1.74, 1.29, 3.01]`), 13.52 tok/s prefill, 40687.15 ms TTFT, 4888.09 MiB RSS, +1066.88 MiB swap delta.
     - `OLMoE-1B-7B` fastest decode (`r1-ub256`): `moe_full_gpu`, `-fit off -ngl all -ctk q8_0 -ctv q8_0 -fa on -lm none -c 4096 -b 2048 -ub 256 -t 8 -n 128` -> **30.46 tok/s** decode, **399.04 tok/s** prefill, 4316.34 MiB RSS (vs `r1-ub1024` 30.44 tok/s decode / 510.67 tok/s prefill / 1178.30 ms TTFT).
     - `OLMoE-1B-7B` P-core thread tuning (`r2-t4` vs `r2-verify-base`): `moe_partial_cpu` (`-ngl all -ncmoe 1`) jumped from **7.02 tok/s** (`-t 8`, 4P+4E) to **22.16 tok/s** (`-t 4`, 4 P-cores only) — a real 3.16× speedup.

6. **Combined 3-Device Dataset Partitioning (`offload-opt analyze working/benchmarks/raw/*.jsonl`):**
   - Loaded and partitioned cleanly with **0 errors**: **12 `(device.id, model.filename)` groups**, **229 total runs**, **184 `ok`**, **45 failed** (`oom_vram`: 19, `timeout`: 19, `error`: 7):
     - `iphone-15` (3 groups: 6 runs, 6 ok)
     - `linux-rtx5070` (5 groups: 137 runs, 116 ok)
     - `macbook-m2-8gb` (4 groups: 86 runs, 62 ok)
   - Ready for Phase 5 charts and technical report consumption without schema collisions.

---

## Findings

Zero **Must fix** items. Four non-blocking findings are documented below for privacy hygiene and Phase 5 report accuracy:

1. **[Should fix · owner: `lead` / user decision] Hardware serial number & unique device identifiers committed in `working/benchmarks/hardware-macbook-m2-8gb-system.txt` (lines 24–26).**
   - Lines 24–26 contain raw `system_profiler SPHardwareDataType` output including `Serial Number (system): [REDACTED]`, `Hardware UUID: [REDACTED]`, and `Provisioning UDID: [REDACTED]` (and `working/benchmarks/hardware-macbook-m2-8gb.json` line 86 contains a local macOS user home path).
   - Because OffloadOptimiser is intended as a public portfolio showcase repo, recommend asking the user whether to redact lines 24–26 of `hardware-macbook-m2-8gb-system.txt` (and filter those lines in `working/benchmarks/run-macbook-m2-8gb.sh` line 249 for future runs). Note that commit `bdeca27` is already pushed to `origin/main`.

2. **[Should fix · owner: `oo-builder` (Phase 5 report / optional metadata polish)] iPhone 15 methodological nuances & `SmolLM2` `file_size_bytes: 0`.**
   - **TTFT prompt-prefix reuse across reps** (`working/benchmarks/iphone15-results.json` lines 49, 78, 107; `working/benchmarks/raw/iphone-15-pocketpal.jsonl` lines 1–3): Rep 1 TTFT is `469 ms` (`mobile_metal_gguf`), `1131 ms` (`mobile_cpu_only`), and `315 ms` (`mobile_metal_kv_q8`), while Reps 2–3 drop to `82/283 ms`, `65/64 ms`, and `52/50 ms`. The Phase 5 technical report must report both mean TTFT and Rep-1 cold TTFT (and note PocketPal AI prompt/KV-cache reuse across repeated prompts) rather than attributing the 139 ms vs 278 ms mean TTFT gap solely to `q8_0` KV quantization.
   - **Single-rep runs (`repetitions: 1`)** on Runs 4–6 (`SmolLM2-1.7B-Instruct`, `Qwen3-4B` f16/ctx2048, `Qwen3-4B` q4_0/ctx1024; `iphone15-results.json` lines 134–137, 163–166, 192–195) vs 3 reps on Runs 1–3 — honestly recorded in `workload.repetitions` and `notes`, and must be footnoted in Phase 5 tables/charts.
   - **Unfilled `file_size_bytes: 0`** on Run 4 (`SmolLM2-1.7B-Instruct-Q4_K_M.gguf`, `iphone15-results.json` line 119; `raw/iphone-15-pocketpal.jsonl` line 4; `summary-iphone-15.json` line 238) left at template default `0` instead of the exact GGUF byte size (valid under schema v1.0, which allows `>= 0`, but worth noting or backfilling if checked on HF later). Also note `Qwen3-1.7B` on iPhone records `repo_id: "Qwen/Qwen3-1.7B-GGUF"` while MacBook resolved `"ggml-org/Qwen3-1.7B-GGUF"` with identical `1,282,439,264` byte size.

3. **[Small · owner: `oo-builder` (Phase 5 report)] MacBook Air M2 power-state transitions & `qwen3-8b` early stop in `working/benchmarks/raw/macbook-m2-8gb-session.log`.**
   - `qwen3-1.7b` (lines 2–3, 23%→20%) and `qwen3-8b` (line 14, 73%) ran on **battery**; `qwen3-4b` (lines 4–5) started on **battery (20%)** (so all 20 JSONL records carry `power_state: "battery"`) and was plugged into **AC power** mid-run (ending at 29% charging); `olmoe-1b-7b` (lines 16–17, 32%→48%) ran on **AC power** (matching `hardware-macbook-m2-8gb.json` / `system.txt` captured at `2026-12-26T18:45:42Z`).
   - `macbook-m2-8gb-qwen3-8b.jsonl` stopped cleanly after trial #22 (`r1-ub256`, 2 hours on battery, 18 swap timeouts + 1 Metal OOM + 3 ok including the full 3-rep `r1-ub128` win at 2.01 tok/s), omitting `r1-ub1024`, `r2-*` (`fit-on` refinement), and the `after-qwen3-8b` session log line. Lines 6–12 of `macbook-m2-8gb-session.log` also preserve two earlier aborted/overwritten sessions before the `--fresh` runs. Phase 5 write-up should accurately state these exact run conditions (power state per model and 22-trial stop on 8B).

4. **[Small · owner: `oo-builder`] `n_cpu_moe: 0` parameter vs omitted `-ncmoe` flag on `OLMoE-1B-7B` `moe_full_gpu` records.**
   - In `working/benchmarks/raw/macbook-m2-8gb-olmoe-1b-7b.jsonl` records #5 and #7–#14 (`moe_full_gpu`), `config.params["n_cpu_moe"]` is `0` while `config.command` intentionally omits `-ncmoe` (per `working/code/src/offload_optimiser/backends/llamacpp.py` line 403, since `-ngl all` without `-ncmoe` already keeps 0 expert layers on CPU). Functionally exact; when quoting the reproducible CLI command in Phase 5, quote `-ngl all` (no `-ncmoe 0` flag) to match the recorded `config.command`.

---

## What Could Not Be Checked on This Linux Host

- **Live macOS Metal inference & thermal behavior:** Could not re-execute `llama-completion` on the Apple M2 (8 GB unified RAM, macOS 27.3) or independently verify MacBook GGUF files on disk (`working/benchmarks/models/` is gitignored and only Linux PC models exist locally).
- **Live iPhone 15 PocketPal AI runs:** Could not independently re-run PocketPal AI `v1.25.1 (163)` on iOS 27.3.1 or inspect screenshots/UI readouts on the physical iPhone 15; verified only the recorded JSON inputs, JSONL transformation, schema compliance, and analysis outputs.
- **Remote Hugging Face URL reachability for MacBook-only repos (`ggml-org/Qwen3-1.7B-GGUF`, `Qwen/Qwen3-4B-GGUF`, `allenai/OLMoE-1B-7B-0125-Instruct-GGUF`):** Did not re-download multi-GB GGUF files to verify SHA-256 hashes against Hugging Face (though `Qwen3-8B-Q4_K_M.gguf` SHA-256 and commit SHA cross-verified identically against the Linux PC manifest).

---

**Verdict:** PASS
**Reviewed:** `working/benchmarks/hardware-macbook-m2-8gb.json`, `working/benchmarks/hardware-macbook-m2-8gb-system.txt`, `working/benchmarks/models-manifest-macbook.json`, `working/benchmarks/raw/macbook-m2-8gb-qwen3-1.7b.jsonl`, `working/benchmarks/raw/macbook-m2-8gb-qwen3-4b.jsonl`, `working/benchmarks/raw/macbook-m2-8gb-qwen3-8b.jsonl`, `working/benchmarks/raw/macbook-m2-8gb-olmoe-1b-7b.jsonl`, `working/benchmarks/raw/macbook-m2-8gb-session.log`, `working/benchmarks/summary-macbook-m2-8gb.md`, `working/benchmarks/summary-macbook-m2-8gb.json`, `working/benchmarks/iphone15-results.json`, `working/benchmarks/raw/iphone-15-pocketpal.jsonl`, `working/benchmarks/summary-iphone-15.md`, `working/benchmarks/summary-iphone-15.json`
**Fingerprint:** 83e8dad0bc2717b39b5746483bc2b352c40623d6858810c450806490c362ee3f  working/benchmarks/summary-macbook-m2-8gb.md
**Fingerprint:** 38b9cddf96790538bae2115bdf85aeea722dc22283b3c92d3d24671c1e953fe9  working/benchmarks/summary-macbook-m2-8gb.json
**Fingerprint:** 21271effec30f828fedc5fe55648c6309c82b10cb54dd604eb21591a06015af4  working/benchmarks/summary-iphone-15.md
**Fingerprint:** d1a4114daeadf87a7a76d666101d3a6e57dac64e3b559db78d0e086883661665  working/benchmarks/summary-iphone-15.json
**Fingerprint:** 8c521a66b41714f52a962fba76a38f349068856cc76faa179437e5241db97471  working/benchmarks/iphone15-results.json
