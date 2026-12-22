# 005 · Review core OffloadOptimiser code & tests (Round 2) · result

**Owner:** oo-checker · **Date:** 2026-12-23 · **Status:** finished

## What I did
1. **Independently inspected modified source and test files in `working/code/` BEFORE reading Fix Round 1 in `003-core-cli-optimizer.result.md`:** audited `pyproject.toml`, `backends/pytorch_hf.py`, `backends/pytorch_worker.py`, `backends/llamacpp.py`, `optimizer.py`, `analyzer.py`, `cli.py`, `schema.py`, `gguf_probe.py`, `monitor.py`, `profiler.py`, `tests/test_pytorch_hf.py`, and `tests/test_optimizer.py`.
2. **Ran the full automated test suite (normal + zero-dependency `psutil=None`):** verified all 52/52 tests pass with zero third-party runtime dependencies.
3. **Executed live CLI and adapter verification commands:** ran `offload-opt profile`, live execution of `PyTorchHFBackend.build_command()`'s emitted `--payload-json` command, live `LlamaCppBackend("auto")` binary resolution and Qwen3 command generation, live `--dry-run` routing on `.gguf` vs. HuggingFace `org/repo`, and live negative error-handling checks on `probe-model`, `optimize`, `analyze`, and `import-mobile`.
4. **Cross-checked against `003-core-cli-optimizer.result.md` Fix Round 1** after forming my independent verdict, and generated `kit-hash` fingerprints.

---

## Verification of Findings 1–8 from `004-review-code.result.md`

- **Finding 1 (Must fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/backends/pytorch_worker.py:352-365` now accepts mutually exclusive `--config` or `--payload-json`.
  - `working/code/src/offload_optimiser/backends/pytorch_hf.py:349-373, 412-422` emits a runnable `config.command` containing `--payload-json '<full JSON>'` preserving `kv_cache`, `max_memory`, `bnb_*`, `offload_folder`, `dtype`, `disable_thinking`, `warmup_runs`, and `repetitions`.
  - `working/code/src/offload_optimiser/backends/pytorch_hf.py:451-471` parses `parse_worker_stdout(res.stdout)` **before** falling back to `classify_failure()` on non-zero exits so structured worker statuses (`oom_vram`, `oom_ram`, `unsupported_flag`) emitted on `exit_code=1` are preserved.
  - **Live proof:** executed emitted `PyTorchHFBackend().build_command(...)` directly (`EXIT=1`, `STDOUT: __OFFLOAD_OPT_RESULT__:{"status": "unsupported_flag", "error_message": "Missing required ML dependency: No module named 'torch'"}`, empty `STDERR`, no `EXIT=2` argparse failure).

- **Finding 2 (Must fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/schema.py:272-292` includes `warmup_runs` and `repetitions` in `TrialConfig.signature()`; `working/code/src/offload_optimiser/optimizer.py:258-262` namespaces `_seen_signatures` by `probe` vs. `verify`, preventing Stage 3 deduplication when `n_prompt <= 128, n_gen <= 32`.
  - `working/code/src/offload_optimiser/optimizer.py:284-305, 428-438, 996-1006` verifies the lowest-memory usable Stage 1/2 candidate at `verify_wl` (`stage="stage3_verify"`).
  - `working/code/src/offload_optimiser/analyzer.py:93-132` (`_select_ranking_pool`) filters out `stage1_`/`stage2_` short probes and prefers max `n_prompt` + multi-rep verification runs before Pareto ranking; `working/code/tests/test_optimizer.py:144` now computes TTFT using `float(cfg.n_prompt)`.
  - Verified via passing tests `test_short_probe_never_beats_faster_3rep_512_verification_run` and `test_stage3_not_skipped_at_short_prompt_and_lowest_memory_verified`.

- **Finding 3 (Must fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/profiler.py:20` adds `llama-completion` to `CLI_TOOLS` (verified live: `[OK] llama-completion /usr/sbin/llama-completion (version: 1.2.0-dev (build 13368, commit 7b923e60af))`).
  - `working/code/src/offload_optimiser/backends/llamacpp.py:139-148, 505-526` and `cli.py:296-300` default `--llama-cli` to `"auto"`, resolving `/usr/sbin/llama-completion` and emitting `-no-cnv` + `--reasoning off` on Qwen3 (verified live).
  - `working/code/src/offload_optimiser/backends/llamacpp.py:269-275, 828-833` derives fallback `ttft_ms = n_prompt / pp_tps * 1000 + 1000 / tg_tps` with an explicit note when `llama_perf_context_print` is absent.

- **Finding 4 (Must fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/backends/pytorch_hf.py:86-170` cleanly separates `accelerate_gpu_cpu` (`offload_folder=None`) from `accelerate_disk` (sets `offload_folder` and tightens `max_memory` below `weights_gib` when `max_cpu_gib` is unset).
  - `working/code/src/offload_optimiser/backends/pytorch_hf.py:325-333` validates `bitsandbytes` when `airllm_compression in ("4bit", "8bit")`, and `optimizer.py:907-918` falls back to `airllm_compression=None` when `bitsandbytes` is absent.
  - `working/code/src/offload_optimiser/backends/pytorch_hf.py:89-95, 113-133` leaves `max_memory=None` by default on unified-memory macOS (`mps`) for `accelerate_gpu_cpu` and includes `"mps"` for `accelerate_disk`; `pytorch_worker.py:69-103` resolves `input_ids` placement across `hf_device_map`, input embeddings, CUDA, and MPS.

- **Finding 5 (Must fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/optimizer.py:1013-1019, 1044-1062`, `backends/llamacpp.py:663-667`, `backends/pytorch_hf.py:299-304`, and `cli.py:76-88` route `.gguf` strictly to `llama.cpp` and HF repos/dirs strictly to `pytorch_hf` under `--backend auto` (verified live: GGUF dry-run planned 18 `llama.cpp` trials / 0 `pytorch_hf`; HF dry-run planned 5 `pytorch_hf` trials / 0 `llama.cpp`).
  - `working/code/src/offload_optimiser/gguf_probe.py:303-366` and `cli.py:47, 100` fail fast with `EXIT=2` and a clean message on nonexistent local paths in `probe-model` and non-`--dry-run` `optimize` (verified live).

- **Finding 6 (Should fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/cli.py:179-262` catches missing/malformed file errors cleanly (`EXIT=2`, no traceback — verified live on `analyze` and `import-mobile`).
  - `working/code/src/offload_optimiser/analyzer.py:199-353` and `cli.py:330-331` partition `analyze` by `(device.id, model.filename)` and add `--device` / `--model` filters.

- **Finding 7 (Should fix) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/monitor.py:87-107, 231-233` adds stdlib `ps -o rss= -p <pid>` fallback when `psutil` and `/proc/<pid>/status` are absent (verified via live subprocess test `test_macos_ps_rss_fallback_when_psutil_and_proc_absent`).

- **Finding 8 (Small) — VERIFIED FIXED:**
  - `working/code/src/offload_optimiser/profiler.py:244-266` checks `"nvidia-ml-py"` only when `mod_name == "pynvml"`.
  - `working/code/src/offload_optimiser/backends/pytorch_worker.py:106-147, 253-264` wires `disable_thinking` (and optional `use_chat_template`) cleanly and documents raw `tokenizer.encode()` parity with `llama-completion -no-cnv`.

---

## Exact Live Command Verification Outputs

1. **Test suite (normal):**
   `PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v`
   → `Ran 52 tests in 2.246s / OK`
2. **Test suite (`psutil=None` zero-dependency check):**
   `PYTHONPATH=working/code/src:working/code python3 -c 'import sys, unittest; sys.modules["psutil"] = None; ...'`
   → `Ran 52 tests in 2.249s / OK`
3. **Live `offload-opt profile`:**
   Detected `linux-rtx5070`, `RTX 5070 (12,227 MiB VRAM)`, `power_state: ac`, and `[OK] llama-completion /usr/sbin/llama-completion (version: 1.2.0-dev (build 13368, commit 7b923e60af))`.
4. **Live `LlamaCppBackend("auto")` resolution:**
   `BINARY: llama-completion`, `CAPS.binary: /usr/sbin/llama-completion`, `CAPS.supports_no_conversation: True`, `CMD_HEAD` includes `--reasoning off ... -no-cnv`.
5. **Live `PyTorchHFBackend` emitted `--payload-json` command:**
   `EXIT: 1`, `STDOUT: __OFFLOAD_OPT_RESULT__:{"status": "unsupported_flag", "error_message": "Missing required ML dependency: No module named 'torch'"}`, `STDERR: <empty>`.
6. **Live `--backend auto` dry-run routing:**
   - `--model Qwen3-30B-A3B-Q4_K_M.gguf --file-size-gb 18.0 --n-layers 48 --dry-run` → `Planned trials (18):` all `llama.cpp` (0 `pytorch_hf`).
   - `--model Qwen/Qwen3-8B --file-size-gb 16.0 --n-layers 36 --dry-run` → `Planned trials (5):` all `pytorch_hf` (0 `llama.cpp`).
7. **Live CLI negative error checks (zero tracebacks, all `EXIT=2`):**
   - `probe-model /nonexistent/model.gguf` → `Error: Model path does not exist: '/nonexistent/model.gguf'...` (`EXIT=2`)
   - `optimize --model /nonexistent/model.gguf` → `Error: Model path does not exist: '/nonexistent/model.gguf'...` (`EXIT=2`)
   - `analyze /nonexistent/file.jsonl` → `Error: [Errno 2] No such file or directory: '/nonexistent/file.jsonl'` (`EXIT=2`)
   - `import-mobile --output /tmp/oo_test_unused.jsonl --from-json /nonexistent/mobile.json` → `Error: [Errno 2] No such file or directory: '/nonexistent/mobile.json'` (`EXIT=2`)

---

## Findings
None. All 8 prior findings (5 Must-fix, 2 Should-fix, 1 Small) are resolved with zero regressions.

## Done when
- [x] Independently inspected modified source and test files in `working/code/` before reading Fix Round 1 summary in `003-core-cli-optimizer.result.md`
- [x] Executed the full test suite (normal + `psutil=None`) and live CLI verification commands, citing exact outputs
- [x] Verified all 8 findings (Findings 1–8) from `004-review-code.result.md` and checked for regressions
- [x] Written `agy-kit/tasks/005-review-code-r2.result.md` with verdict, reviewed paths, and fingerprints
- [x] Added `done:` line to `agy-kit/STATUS.md` and pinged lead

## Couldn't check
- **Live multi-GB model inference (`llama-completion` & `PyTorch/HF`):** Per Phase 3 scope, no multi-GB model downloads or PyTorch/CUDA venv installs were performed yet; real end-to-end runs on RTX 5070, M2 MacBook, and iPhone 15 will be verified in Phase 4.
- **Live macOS `sysctl` / `vm_stat` / Metal / `ps` execution on Darwin:** Verified via unit tests and live Linux `ps` fallback subprocess test; live macOS execution happens in Phase 4.

## Questions
None for the user.

**Verdict:** PASS
**Reviewed:** `working/code/pyproject.toml`, `working/code/src/offload_optimiser/cli.py`, `working/code/src/offload_optimiser/backends/pytorch_hf.py`, `working/code/src/offload_optimiser/backends/pytorch_worker.py`, `working/code/src/offload_optimiser/backends/llamacpp.py`, `working/code/src/offload_optimiser/optimizer.py`, `working/code/src/offload_optimiser/analyzer.py`, `working/code/src/offload_optimiser/schema.py`, `working/code/src/offload_optimiser/gguf_probe.py`, `working/code/src/offload_optimiser/monitor.py`, `working/code/src/offload_optimiser/profiler.py`, `working/code/tests/test_pytorch_hf.py`, `working/code/tests/test_optimizer.py`
**Fingerprint:** 0f9fade3eb8b354256f851d437e175430a7f020e2c9e0614aa42ae22d1067e03  working/code/pyproject.toml
**Fingerprint:** 81771d6a5e0d4be726554c4f44f60a9e3b815bc07f61825bad65e95707d7fce3  working/code/src/offload_optimiser/cli.py
