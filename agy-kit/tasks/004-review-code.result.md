# 004 · Review core OffloadOptimiser code & tests · result

**Owner:** oo-checker · **Date:** 2026-12-22 · **Status:** finished

## What I did
1. **Inspected all 21 files in `working/code/` independently BEFORE opening `003-core-cli-optimizer.result.md`:** read `pyproject.toml`, every module in `src/offload_optimiser/` (`__init__.py`, `__main__.py`, `schema.py`, `profiler.py`, `gguf_probe.py`, `monitor.py`, `optimizer.py`, `analyzer.py`, `cli.py`, `backends/__init__.py`, `backends/base.py`, `backends/llamacpp.py`, `backends/pytorch_hf.py`, `backends/pytorch_worker.py`), and all 8 test modules in `tests/`.
2. **Ran the real test suite and live CLI commands:** executed all 35 tests (`unittest discover`), re-ran all 35 tests with `sys.modules["psutil"] = None` to prove zero third-party dependency coupling, ran live `profile`, `profile --json`, `optimize --dry-run`, and probed negative/error cases (`missing PyTorch deps`, `missing llama-cli`, `analyze` on missing file, `probe-model` on missing `.gguf`, `import-mobile` missing args, and executing `PyTorchHFBackend`'s emitted `repro_cmd`).
3. **Verified against installed binaries and upstream primary C++/Python sources:** checked `/usr/sbin/llama-cli --help`, `/usr/sbin/llama-bench --help`, and `/usr/sbin/llama-completion --help` (build 13368, commit `7b923e60af`), and read `ggml-org/llama.cpp` `tools/cli/cli.cpp`, `tools/cli/cli-context.cpp`, `tools/cli/cli-server.h`, `tools/completion/completion.cpp`, and `lyogavin/airllm` `airllm_base.py` via `jina` `read_url`.
4. Read `agy-kit/tasks/003-core-cli-optimizer.result.md` last to cross-check `oo-builder`'s summary against my independent findings.

---

## Passed items (with concrete proof)
- **Automated test suite & zero-dependency lazy imports:**
  - `PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v` passed **35/35 tests in 1.651s** (`OK`) on a host without `torch`, `transformers`, `accelerate`, `bitsandbytes`, `airllm`, `mlx_lm`, or `pynvml`.
  - Re-running with `sys.modules['psutil'] = None` also passed **35/35 tests in 1.641s**.
  - Verified via `grep` across `working/code/` that all third-party imports (`psutil`, `torch`, `transformers`, `airllm`) occur lazily inside function/method bodies (`profiler.py:435`, `monitor.py:160`, `pytorch_worker.py:65-66, 98`).
- **Live hardware profiler (`profile` & `profile --json`):**
  - Correctly detected `linux-rtx5070`, `AMD Ryzen 7 7800X3D 8-Core Processor (8C / 16T)`, `31,190 MiB` RAM, `NVIDIA GeForce RTX 5070 — 12,227 MiB VRAM [driver 620.85.02]`, `power_state: "ac"` (properly ignoring wireless peripheral `scope=Device` / `hidpp_*` batteries in `profiler.py:277-287`), installed `llama-*` binaries (`build 13368`), and missing Python ML packages without importing CUDA.
- **JSONL v1.0 schema & crash-safe logging (`schema.py`):**
  - Verified all top-level and nested keys in `HardwareProfile.to_device_record()`, `ModelSpec.to_model_record()`, `WorkloadSpec.to_workload_record()`, `TrialMetrics.to_dict()`, and `BenchmarkRecord` match `working/research/benchmark-plan-v1.md:81-163`.
  - `JsonlLogger` validates every record prior to `O_APPEND` + `os.fsync` (`schema.py:427-440`) and supports atomic `mkstemp` + `os.replace` (`schema.py:442-465`).
- **Zero invented benchmark numbers:**
  - Inspected all 8 test files; all synthetic/mocked data is explicitly labeled (`"MOCKED TEST RECORD"` in `test_analyzer_schema.py:87`, `SyntheticMockBackend` docstring + `"MOCKED TEST DATA"` in `test_optimizer.py:24-28, 157`, `"Mocked mobile schema test"` in `test_analyzer_schema.py:171`).
- **Research review Findings 1–3 (`002-review-research.result.md`):**
  - **Finding 1 (`\.ffn_.*exps=CPU`):** `LLAMA_MOE_EXPS_REGEX = r"\.ffn_.*exps=CPU"` in `backends/llamacpp.py:31`, wired into both `build_llama_cli_command` (`lines 356, 377`) and `build_llama_bench_command` (`line 535` with `;` separator).
  - **Finding 2 (macOS AirLLM guard):** Explicitly blocked on non-Linux in `backends/pytorch_hf.py:210-216`, `backends/pytorch_worker.py:92-96`, and `optimizer.py:855`.
  - **Finding 3 (runtime `--help` probing):** `parse_llamacpp_help` (`backends/llamacpp.py:76-135`) accurately detects `-lm` (`true`) vs `--no-mmap`/`--mlock` (`false`), `-fa [on|off|auto]` (`true`), `-fit` (`true`), `-cmoe`/`-ncmoe`/`--moe-cache-mib`/`-ncffn` (`true`), and `--moe-cache-fit` (`false`) on live `/usr/sbin/llama-cli` build 13368.
  - **Finding 4 (`--reasoning off` for Qwen3):** Properly passed as `--reasoning off` in `backends/llamacpp.py:476-480` when `model_family == "qwen3"` and `supports_reasoning` is true *(see Finding 8 below regarding unused `disable_thinking` in `pytorch_worker.py`)*.

---

## Exact Live Command Verification Outputs Cited

1. **Test suite:** `PYTHONPATH=working/code/src:working/code python3 -m unittest discover -s working/code/tests -v` → `Ran 35 tests in 1.651s / OK`.
2. **Missing backend clean exit:** `PYTHONPATH=working/code/src python3 -m offload_optimiser optimize --model Qwen/Qwen3-8B --backend pytorch_hf` → printed clear install instructions to `stderr` and exited with `EXIT=2`.
3. **Broken PyTorch reproducible command test:**
   ```text
   $ PYTHONPATH=working/code/src python3 -m offload_optimiser.backends.pytorch_worker --model Qwen/Qwen3-8B --mode bnb_4bit --ctx-size 4096 --n-prompt 512 --n-gen 128
   usage: python3 -m offload_optimiser.backends.pytorch_worker [-h] --config CONFIG
   python3 -m offload_optimiser.backends.pytorch_worker: error: the following arguments are required: --config
   EXIT=2
   ```
4. **CLI error-handling probes:**
   - `offload-opt analyze /nonexistent/file.jsonl` → uncaught 18-line `FileNotFoundError` traceback (`EXIT=1`).
   - `offload-opt probe-model /nonexistent/model.gguf` → `EXIT=0` with fallback `{"n_layers": 32, "file_size_bytes": 0, "estimated_kv_f16_4k_mb": 512.0}`.
   - `offload-opt optimize --model Qwen3-30B-A3B-Q4_K_M.gguf --file-size-gb 18.0 --n-layers 48 --dry-run` → planned 23 trials including trials 19–23 running `pytorch_hf` (`bnb_4bit`, `bnb_8bit`, `accelerate_gpu_cpu`) against a `.gguf` filename.

---

## Findings

1. **`PyTorchHFBackend` logs non-working `config.command` strings (`EXIT=2`) and discards structured worker failure statuses (`oom_vram`, `oom_ram`, `unsupported_flag`) when `pytorch_worker.py` exits `1`**
   - **Severity:** **Must fix**
   - **Location:** `working/code/src/offload_optimiser/backends/pytorch_hf.py:235-260, 297, 306-359` and `working/code/src/offload_optimiser/backends/pytorch_worker.py:252-260`
   - **Owner:** `oo-builder`
   - **Details:**
     - **Broken reproducible command (`PLAN.md:63`, `benchmark-plan-v1.md:133`):** `PyTorchHFBackend.run_trial()` writes `repro_cmd = shlex.join(self.build_command(model, config, workload))` (`pytorch_hf.py:297`) into JSONL `config.command`, producing `python3 -m offload_optimiser.backends.pytorch_worker --model ... --mode ... --ctx-size ... --n-prompt ... --n-gen ...`. However, `pytorch_worker.main()` (`pytorch_worker.py:252-255`) **only** accepts `--config <path>` (`required=True`) and immediately fails with `EXIT=2: error: the following arguments are required: --config` (verified live above). Even if those 5 flags were parsed, `repro_cmd` also drops `kv_cache`, `max_memory`, `bnb_*`, and `offload_folder`. Make `pytorch_worker.py` accept either `--config <file>` or inline `--payload-json '<json>'` (or full CLI flags) so `config.command` actually reproduces the exact trial when copied from the report.
     - **Unreachable structured failure handler (`pytorch_hf.py:306` vs `344`):** `pytorch_worker.main()` prints `__OFFLOAD_OPT_RESULT__:<json>` to `stdout` and returns `1` whenever `result.get("status") != "ok"` (`pytorch_worker.py:260`). Because `run_trial()` checks `if res.timed_out or res.exit_code != 0:` (`pytorch_hf.py:306`) *before* calling `parse_worker_stdout(res.stdout)` (`pytorch_hf.py:326`), lines 344–359 (`if parsed.get("status") != "ok":`) are **dead code** in real execution! When `execute_payload()` catches `ImportError` (`status="unsupported_flag"`), macOS AirLLM (`status="unsupported_flag"`), or `MemoryError()` with an empty message (`status="oom_ram"`), no traceback is printed to `stderr`, so `classify_failure()` fails to match its regexes and misclassifies the run as `"error"` with raw JSON as `error_message`. Parse `parse_worker_stdout(res.stdout)` *before* falling back to `classify_failure()` on non-timeout exits.

2. **Stage 1–2 short probes (`n_prompt=128, n_gen=32, reps=1`) and Stage 3 verification runs (`n_prompt=512, n_gen=128, reps=3`) are pooled directly in `compute_pareto_summary()`, corrupting `fastest_prefill_or_ttft` and `pareto_frontier` (plus signature collision at `n_prompt<=128, n_gen<=32`)**
   - **Severity:** **Must fix**
   - **Location:** `working/code/src/offload_optimiser/optimizer.py:179-191, 255-269, 954-958`, `working/code/src/offload_optimiser/analyzer.py:41-63, 117-157`, `working/code/src/offload_optimiser/schema.py:272-284`, and `working/code/tests/test_optimizer.py:149`
   - **Owner:** `oo-builder`
   - **Details:**
     - `ttft_ms_mean` is total wall-clock milliseconds to first token (`~ n_prompt / pp_tps * 1000`). Stage 1–2 probes use `probe_wl` (`n_prompt=128, n_gen=32, repetitions=1`), while Stage 3 verification uses `verify_wl` (`n_prompt=512, n_gen=128, repetitions=3` — **4× more prompt tokens**).
     - `AutoOptimizer.run()` records both probe and verification runs in `self._records` (and `--output` JSONL) and passes `self._records` unfiltered to `compute_pareto_summary()` (`optimizer.py:957`). `compute_pareto_summary()` picks `min(ttft_ms_mean)` (`analyzer.py:120`) and `_dominates()` compares raw `ttft_ms_mean` (`analyzer.py:45-62`) across all `ok_records`. Consequently, on real hardware a 1-rep `n_prompt=128` Stage 2 probe at `400 tok/s` (`ttft ≈ 320 ms`) beats a 2× faster 3-rep `n_prompt=512` Stage 3 config at `800 tok/s` (`ttft ≈ 640 ms`), and 1-rep short probes pollute the Pareto frontier!
     - `tests/test_optimizer.py:149` masked this bug in unit tests by hardcoding `512.0 / max(pp, 1.0) * 1000.0` instead of `cfg.n_prompt / max(pp, 1.0) * 1000.0`.
     - In addition: (a) `TrialConfig.signature()` (`schema.py:272-283`) omits `repetitions` / `warmup_runs`, so if `--n-prompt 128 --n-gen 32` is passed, `_run_or_plan()` (`optimizer.py:255`) deduplicates and skips the 3-rep Stage 3 verification run; and (b) `top2` selection (`optimizer.py:370-383, 911-915`) sorts strictly by `tg_tps_mean`, so the lowest-memory usable baseline (e.g., `cpu_only` / `-cmoe`) is never verified at `verify_wl` (`512/128`, 3 reps).
     - **Fix:** Include `(workload.warmup_runs, workload.repetitions)` in `_seen_signatures`; also verify the lowest-memory usable Stage 1/2 candidate at `verify_wl` if not already in `top2`; filter/prefer verification-workload runs over short `stage1`/`stage2` probes when computing Pareto winners/frontier (both in `AutoOptimizer.run()` and `offload-opt analyze`); and update `test_optimizer.py:149` to use `cfg.n_prompt`.

3. **Installed `llama-cli` (`1.2.0-dev` build 13368) is the new HTTP chat frontend that never prints `llama_perf_context_print` (`load_time_s` and `ttft_ms` are always `None`), whereas installed `/usr/sbin/llama-completion` prints all 4 required timing metrics directly in-process**
   - **Severity:** **Must fix**
   - **Location:** `working/code/src/offload_optimiser/backends/llamacpp.py:197-249, 313-498, 571-611`, `working/code/src/offload_optimiser/profiler.py:20`, and `working/code/src/offload_optimiser/cli.py:232`
   - **Owner:** `oo-builder`
   - **Details:**
     - Verified directly in `ggml-org/llama.cpp` `tools/cli/cli.cpp`, `tools/cli/cli-context.cpp`, and `tools/cli/cli-server.h`: in `llama.cpp` 1.2.0-dev (build 13368 installed on this PC), `llama-cli` sets `params.verbosity = LOG_LEVEL_ERROR` (`cli.cpp:14`), binds a random localhost TCP port (`common_http_get_free_port()`, `cli-server.h:16`), spawns an internal `llama_server` thread, and prints only `[ Prompt: %.1f t/s | Generation: %.1f t/s ]` (`cli-context.cpp:241`). It **never** calls `llama_perf_context_print`.
     - As a result, `parse_llama_cli_perf()` (`llamacpp.py:237-248`) only ever populates `pp_tps` and `tg_tps`, leaving **`load_time_s = None` and `ttft_ms_mean = None` on 100% of `llama.cpp` runs** on this machine—violating Required Metrics in `benchmark-plan-v1.md:60-61` and preventing TTFT Pareto comparison.
     - Meanwhile, `/usr/sbin/llama-completion` (`tools/completion/completion.cpp`, also installed on this PC at `/usr/bin/llama-completion` & `/usr/sbin/llama-completion`, build 13368) is the direct non-server completion binary: verified via `/usr/sbin/llama-completion --help` and `completion.cpp:413` (`common_perf_print(ctx, smpl)`) that it supports **all** modern offload flags (`-lm`, `-cmoe`, `-ncmoe`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `-ncffn`, `-fit/-fitt/-fitc`, `-ctk/-ctv`, `-fa`, `--reasoning`, `-no-cnv`, `-st`, `--perf`), binds zero network ports, and outputs full `llama_perf_context_print` (`load time`, `prompt eval time`, `eval time`).
     - **Fix:** Add `llama-completion` to `profiler.CLI_TOOLS`; when `--llama-cli` is left at default (`auto` / `llama-completion` if available, else `llama-cli`), prefer `llama-completion` (and prefer `-no-cnv` over `-st` on `llama-completion` for deterministic raw prompt prefill parity with `PyTorch/HF`, while keeping `--reasoning off` when chat mode is used); and if modern `llama-cli` summary output is ever used without `llama_perf_context_print`, derive fallback `ttft_ms` from `n_prompt / pp_tps` + `1 / tg_tps` (with a note) rather than leaving `ttft_ms_mean` silently `None`.

4. **`accelerate_gpu_cpu` and `accelerate_disk` construct identical `from_pretrained` arguments, and macOS Apple Silicon (`mps`) `accelerate` breaks on `max_memory={"cpu": ...}` + `exec_device="cpu"`**
   - **Severity:** **Must fix**
   - **Location:** `working/code/src/offload_optimiser/backends/pytorch_hf.py:71-83, 111-114, 209-220, 282-294` and `working/code/src/offload_optimiser/backends/pytorch_worker.py:116-125, 167-169`
   - **Owner:** `oo-builder`
   - **Details:**
     - **Duplicate `accelerate_gpu_cpu` vs `accelerate_disk` behavior:** `PyTorchHFBackend.run_trial()` unconditionally creates `offload_dir` and passes `offload_dir=offload_dir` to `build_worker_payload()` (`pytorch_hf.py:283-293`). In `build_worker_payload()` (`pytorch_hf.py:76-83, 112`), `accelerate_gpu_cpu` and `accelerate_disk` produce the **exact same** `max_memory = {"0": f"{gpu_gib}GiB", "cpu": f"{cpu_gib}GiB"}` and `offload_folder = offload_dir`, and `pytorch_worker.py:116-144` never distinguishes the two modes. Thus on a model that fits in `GPU + CPU` (like `Qwen3-8B` BF16 ~16 GB on the 12 GB VRAM + 32 GB RAM PC with `--include-extreme`), `accelerate_disk` offloads zero layers to disk and just re-runs `accelerate_gpu_cpu` under a misleading `"accelerate_disk"` label; conversely, if a model exceeds `GPU + CPU`, `accelerate_gpu_cpu` silently spills to disk because `offload_folder` is set. Restrict disk spilling (`offload_folder`) to `accelerate_disk` (or `bnb_8bit_cpu_offload` if needed), and in `accelerate_disk` tighten `max_memory["cpu"]` below model weight size when `max_cpu_gib` is unset so disk offloading is genuinely exercised.
     - **AirLLM `compression='4bit'` requires `bitsandbytes`:** Verified in `lyogavin/airllm` `airllm_base.py:84-87` that `compression in ('4bit', '8bit')` raises `ImportError` if `bitsandbytes` is not installed. `optimizer.py:859` defaults AirLLM to `airllm_compression="4bit"`, while `pytorch_hf.py:210-220` checks only `airllm` and not `bitsandbytes`. Either check `bitsandbytes` in `validate_config` when `airllm_compression` is non-`None` or fall back to `airllm_compression=None` when `bitsandbytes` is absent.
     - **macOS MPS device mismatch:** On `darwin` (`hardware.is_unified_memory == True`), `build_worker_payload` (`pytorch_hf.py:80-82`) builds `max_memory = {"cpu": f"{cpu_gib}GiB"}` (omitting `"mps"`, which forces `accelerate` to exclude the Apple GPU), and `pytorch_worker.py:167` hardcodes `exec_device = "cuda:0" if torch.cuda.is_available() else "cpu"`, putting `input_ids` on `"cpu"` even when a model runs on `"mps"` (causing a device-mismatch `RuntimeError`). Leave `max_memory=None` by default on unified-memory MPS for `accelerate_gpu_cpu` (or include `"mps"`), and place `input_ids` on the model's input embedding device (with `"mps"` awareness).

5. **Default `--backend auto` plans/runs `pytorch_hf` on `.gguf` files and `llama.cpp` (~15 binary-search trials) on HuggingFace directories/repo IDs, and non-`--dry-run` fails to reject missing local model files upfront**
   - **Severity:** **Must fix**
   - **Location:** `working/code/src/offload_optimiser/cli.py:38-120`, `working/code/src/offload_optimiser/optimizer.py:940-979`, `working/code/src/offload_optimiser/backends/llamacpp.py:613-634`, `working/code/src/offload_optimiser/backends/pytorch_hf.py:195-234`, and `working/code/src/offload_optimiser/gguf_probe.py:303-348`
   - **Owner:** `oo-builder`
   - **Details:**
     - Verified live in `--dry-run`: passing `--model Qwen3-30B-A3B-Q4_K_M.gguf` with default `--backend auto` plans `pytorch_hf` trials (`bnb_4bit`, `bnb_8bit`, `accelerate_gpu_cpu`) against the `.gguf` file. Once PyTorch deps are installed in Phase 4, `--backend auto` on a `.gguf` file will execute 3–5 failing `AutoTokenizer.from_pretrained("...gguf")` subprocesses, and `--backend auto` on an HF repo/directory (`Qwen/Qwen3-8B`) will execute ~15 failing `llama-cli -m Qwen/Qwen3-8B` binary-search trials. Route `.gguf` models to `llama.cpp` and HF directories / `org/repo` IDs to `pytorch_hf` in `auto` mode (and reject incompatible model formats in each adapter's `validate_config`).
     - Also verified live: `offload-opt probe-model /nonexistent/model.gguf` exits `0` with synthetic fallback values (`n_layers=32`), and `offload-opt optimize --model /nonexistent/model.gguf` (without `--dry-run`) runs every binary-search trial against the nonexistent file instead of failing fast. Reject nonexistent `.gguf` / filesystem paths immediately in `probe-model` and non-`--dry-run` `optimize` with a clear error message and non-zero exit code (keep synthetic fallback only for `--dry-run` or valid `org/repo` HF IDs).

6. **`offload-opt analyze` / `import-mobile` leak raw Python tracebacks on missing/malformed files, and `compute_pareto_summary()` mixes multiple models/devices into one global winner**
   - **Severity:** Should fix
   - **Location:** `working/code/src/offload_optimiser/cli.py:149-164` and `working/code/src/offload_optimiser/analyzer.py:93-168`
   - **Owner:** `oo-builder`
   - **Details:**
     - Verified live: `offload-opt analyze /nonexistent/file.jsonl` prints an uncaught 18-line `FileNotFoundError` traceback instead of a clean `stderr` error message and exit code `2` (same for `ValueError` / `JSONDecodeError` on malformed JSONL in `analyze` and `import-mobile --from-json`).
     - In `tests/test_cli.py:61-126`, an iPhone 15 `Qwen3-1.7B` record is appended into a Linux PC `Qwen3-14B` JSONL and analyzed together; `compute_pareto_summary()` computes one global `lowest_memory` / `fastest_decode` across mixed `(device.id, model.filename)` pairs, allowing a 1.7B mobile run to win "Lowest Peak Memory" over a 14B desktop run. Either warn/partition by `(device.id, model.filename)` in `analyze` or add `--device` / `--model` filtering.

7. **`ProcessMonitor` has no stdlib macOS RSS fallback when `psutil` is absent**
   - **Severity:** Should fix
   - **Location:** `working/code/src/offload_optimiser/monitor.py:174-211`
   - **Owner:** `oo-builder`
   - **Details:** Because `pyproject.toml` has `dependencies = []`, running on the 8 GB M2 MacBook without `psutil` has neither `/proc/<pid>/status` nor `nvidia-smi`, leaving `peak_rss_mb = None` and `effective_memory_mb() = None` on all MacBook runs (which disables `lowest_memory` Pareto ranking). Adding a zero-dependency POSIX fallback on `darwin` (e.g., `ps -o rss= -p <pid>` in KiB when `self._psutil is None` and `/proc` is absent) guarantees MacBook RSS capture out of the box.

8. **Copy-paste `"pynvml"` metadata fallback in `detect_python_libs()` and unused `disable_thinking` payload field in `pytorch_worker.py`**
   - **Severity:** Small
   - **Location:** `working/code/src/offload_optimiser/profiler.py:257` and `working/code/src/offload_optimiser/backends/pytorch_worker.py:51-60` (vs `backends/pytorch_hf.py:135`)
   - **Owner:** `oo-builder`
   - **Details:**
     - `profiler.py:257` iterates `for dist_name in (mod_name, dist_map.get(mod_name, mod_name), "pynvml"):` for *every* module in `PYTHON_ML_LIBS`; only check `"pynvml"` / `"nvidia-ml-py"` when `mod_name == "pynvml"`.
     - `pytorch_hf.py:135` sets `"disable_thinking"` in the worker JSON payload, but `pytorch_worker.py` never reads `payload.get("disable_thinking")`. Either wire it into tokenizer chat-template formatting if chat templates are used, or add a clear comment/note that raw `tokenizer.encode()` bypasses chat templates (matching `llama-completion -no-cnv`).

---

## Done when
- [x] Independently inspected `working/code/` source and tests before reading `003-core-cli-optimizer.result.md`
- [x] Executed the full test suite and live CLI smoke commands (`profile`, `--dry-run`, error cases) and cited exact outputs
- [x] Audited all 4 research review notes (Findings 1–4), schema conformance, OOM/timeout handling, and lazy ML imports
- [x] Written `agy-kit/tasks/004-review-code.result.md` with numbered findings, verdict, reviewed paths, and fingerprints (omitted per FAIL rules)
- [x] Added `done:` line to `agy-kit/STATUS.md` and pinged lead

## Couldn't check
- **Live GPU model loading & generation:** Per Phase 3 rules (no multi-GB model downloads yet, and `torch`/`transformers`/`accelerate`/`bitsandbytes`/`airllm` are not installed in system Python 3.14), live end-to-end inference runs will be verified in Phase 4 once Must-fix items 1–5 are resolved.
- **Live macOS `sysctl` / `vm_stat` / Metal execution:** Verified via unit tests and static inspection; live runs on the 8 GB MacBook happen in Phase 4.

## Questions
None for the user.

**Verdict:** FAIL
**Reviewed:** `working/code/pyproject.toml`, `working/code/src/offload_optimiser/__init__.py`, `working/code/src/offload_optimiser/__main__.py`, `working/code/src/offload_optimiser/schema.py`, `working/code/src/offload_optimiser/profiler.py`, `working/code/src/offload_optimiser/gguf_probe.py`, `working/code/src/offload_optimiser/monitor.py`, `working/code/src/offload_optimiser/optimizer.py`, `working/code/src/offload_optimiser/analyzer.py`, `working/code/src/offload_optimiser/cli.py`, `working/code/src/offload_optimiser/backends/__init__.py`, `working/code/src/offload_optimiser/backends/base.py`, `working/code/src/offload_optimiser/backends/llamacpp.py`, `working/code/src/offload_optimiser/backends/pytorch_hf.py`, `working/code/src/offload_optimiser/backends/pytorch_worker.py`, `working/code/tests/test_analyzer_schema.py`, `working/code/tests/test_cli.py`, `working/code/tests/test_gguf_probe.py`, `working/code/tests/test_llamacpp.py`, `working/code/tests/test_monitor_subprocess.py`, `working/code/tests/test_optimizer.py`, `working/code/tests/test_profiler.py`, `working/code/tests/test_pytorch_hf.py`
