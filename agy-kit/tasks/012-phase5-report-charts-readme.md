# 012 · Phase 5: Benchmark Charts, Technical Report & Portfolio README

**Owner:** oo-builder
**From:** lead · **Date:** 2026-12-28 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Build the Phase 5 portfolio showcase deliverables in `working/report/` backed strictly by our verified 3-device benchmark dataset (229 real runs across Linux RTX 5070 12 GB, MacBook Air M2 8 GB, and iPhone 15 6 GB) and verified research in `working/research/`:
1. Reproducible chart generator (`working/report/generate_charts.py`) + 5 publication-grade charts in `working/report/charts/v1/` (both `.svg` and high-DPI `.png`).
2. Comprehensive technical benchmark report: `working/report/benchmark-report-v1.md`.
3. Polished portfolio GitHub README draft: `working/report/README-v1.md`.

## Inputs
- Approved plan: `agy-kit/PLAN.md` (especially Section 1 Goal & Section 5 What "checked" means)
- Verified research (primary sources & taxonomy):
  - `working/research/offload-taxonomy-v1.md`
  - `working/research/benchmark-plan-v1.md`
- Verified real-hardware benchmark datasets (all PASSED by `oo-checker` in `007` and `011`):
  - Raw JSONL files: `working/benchmarks/raw/*.jsonl` (10 files, 229 total runs, 184 `ok`)
  - Hardware profiles: `working/benchmarks/hardware-linux-rtx5070.json`, `working/benchmarks/hardware-macbook-m2-8gb.json`
  - Model manifests & mobile JSON: `working/benchmarks/models-manifest.json`, `working/benchmarks/models-manifest-macbook.json`, `working/benchmarks/iphone15-results.json`
  - Summaries: `working/benchmarks/summary-linux-rtx5070.{md,json}`, `working/benchmarks/summary-macbook-m2-8gb.{md,json}`, `working/benchmarks/summary-iphone-15.{md,json}`
  - Session log: `working/benchmarks/raw/macbook-m2-8gb-session.log`
  - Checker review notes to honor: `agy-kit/tasks/011-review-phase4b-benchmarks.result.md` (Findings #1–#4)
- CLI & codebase reference: `working/code/src/offload_optimiser/`

## Deliverables & Rules / Limits
1. **Zero invented or hardcoded numbers:**
   - `working/report/generate_charts.py` MUST read all plotted numbers directly from `working/benchmarks/raw/*.jsonl` (and `iphone15-results.json` if needed for Rep-1 cold TTFT). No hardcoded benchmark arrays.
   - Note on plotting stack: `matplotlib` is NOT installed in `.venv` or system Python, while system `python3` + `rsvg-convert` (`/usr/sbin/rsvg-convert`) + `PIL` (`Pillow 13.0.0`) ARE installed. Generate crisp, clean, zero-dependency SVGs from Python and rasterize high-DPI PNGs (`>= 1600px` wide) with `rsvg-convert`.
   - Every chart must be visually legible at 1× normal desktop display AND phone width: clear titles/subtitles, labeled axes with units, direct data labels (no cluttered overlapping text), colorblind-friendly palette, clean white/light background, and source/date footer. Inspect every generated PNG yourself before finishing.
2. **Required charts (`working/report/charts/v1/`, both `.svg` and `.png` with `-v1` suffix):**
   - `chart-01-rtx5070-speedup-v1.{svg,png}` — **Linux PC (RTX 5070 12 GB + 32 GB RAM):** Baseline (`auto-fit` / default) vs. OffloadOptimiser Best Decode (tok/s) across all 5 models (`Qwen3-8B` GGUF, `Qwen3-8B` HF BF16/NF4, `Qwen3-14B`, `Qwen3-30B-A3B` MoE, `Qwen3-32B` Dense), annotated with speedup multipliers and winning strategy names.
   - `chart-02-rtx5070-pareto-v1.{svg,png}` — **RTX 5070 12 GB:** Decode throughput (tok/s) vs. Peak VRAM (MiB) Pareto frontiers for the 3 oversized models (`Qwen3-14B`, `Qwen3-30B-A3B` MoE, `Qwen3-32B` Dense), showing the 12 GB VRAM wall, MoE `-ncmoe` vs. Dense `-ngl`/`-ncffn` scaling, and OOM failures noted clearly.
   - `chart-03-macbook-m2-8gb-v1.{svg,png}` — **MacBook Air M2 (8 GB Unified RAM):** Two-panel chart: (Left) Baseline `auto-fit` vs. OffloadOptimiser Best Decode across all 4 models (`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B` 10.1× rescue, `OLMoE-1B-7B` 6.1× to 30.46 tok/s); (Right) `OLMoE-1B-7B` `-ncmoe 1` P-core thread scaling (`-t 8` 7.02 tok/s vs. `-t 4` 22.16 tok/s, 3.16× speedup) + KV quant RSS reduction.
   - `chart-04-iphone15-mobile-v1.{svg,png}` — **iPhone 15 (6 GB RAM, A16 Bionic, PocketPal AI):** Decode throughput (tok/s) across `Qwen3-1.7B` (CPU-only vs. Metal f16 KV vs. Metal q8_0 KV), `SmolLM2-1.7B` (Metal f16 KV), and `Qwen3-4B` (Metal ctx=2048 f16 KV vs. ctx=1024 q4_0 KV), with clear footnotes for `n=1` single-rep runs on `SmolLM2` and `Qwen3-4B`.
   - `chart-05-cross-device-overview-v1.{svg,png}` — **Cross-Device Constrained-Hardware Landscape:** Best verified decode throughput (tok/s) & model size / memory budget across all 3 hardware tiers (Desktop 12 GB discrete GPU, Laptop 8 GB unified RAM, Phone 6 GB mobile SoC).
3. **Technical Benchmark Report (`working/report/benchmark-report-v1.md`):**
   - Executive summary with headline cross-device table (every number traceable to `working/benchmarks/raw/*.jsonl`).
   - Hardware & software testbeds table (exact specs; **NEVER include** the MacBook serial number, Hardware UUID, Provisioning UDID, or local username home paths).
   - Offload technique taxonomy & mechanics (citing primary sources from `working/research/offload-taxonomy-v1.md`; separate verified facts from commentary/recommendations).
   - Detailed device-by-device analysis embedding all 5 charts via relative paths `charts/v1/chart-0X-...-v1.png`, Pareto tables, and exact reproducible CLI commands.
   - **Mandatory methodological accuracy (from `011` checker audit):**
     - **iPhone 15 TTFT:** Report BOTH mean TTFT and Rep-1 cold TTFT (`469 ms` Metal f16, `1131 ms` CPU, `315 ms` Metal q8_0), explicitly noting PocketPal AI prompt/KV-cache reuse across reps 2–3 rather than attributing the mean TTFT drop solely to `q8_0` KV cache.
     - **iPhone 15 single-rep runs & metadata:** Footnote `repetitions: 1` on `SmolLM2-1.7B` and `Qwen3-4B` (vs. 3 reps on `Qwen3-1.7B`), and note `SmolLM2` `file_size_bytes: 0` in the recorded JSON metadata.
     - **MacBook Air M2 power states & 8B early stop:** State exact power state per model (`Qwen3-1.7B` & `Qwen3-8B` on battery; `Qwen3-4B` started on battery and plugged into AC mid-run; `OLMoE-1B-7B` on AC) and that `Qwen3-8B` stopped after trial #22 (18 swap timeouts, 1 real Metal OOM, 3 `ok` including the full 3-rep `-ngl 2 -ub 128` win at 2.01 tok/s).
     - **OLMoE CLI flag accuracy:** Quote `-ngl all` (no `-ncmoe 0` flag) for `moe_full_gpu` commands to match the recorded `config.command` exactly.
     - **Linux RTX 5070 desktop VRAM baseline:** Note the ~1.4 GB display server VRAM overhead and PyTorch/HF vs. `llama.cpp` trade-offs honestly.
   - Practical Decision Matrix ("Given my GPU/RAM and model architecture, which offload method wins?").
   - Reproducibility section (how to re-run `offload-opt`, benchmark scripts, and `generate_charts.py`).
4. **Portfolio GitHub README (`working/report/README-v1.md`):**
   - Clean, scannable portfolio presentation for GitHub: concise elevator pitch, badges/key stats, headline 3-device results table, 3 embedded showcase charts (using repo-root paths `working/report/charts/v1/chart-01-rtx5070-speedup-v1.png`, `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.png`, `working/report/charts/v1/chart-05-cross-device-overview-v1.png` so they render on GitHub when `README-v1.md` is promoted to root `README.md`), architecture overview (Profiler → 3-Stage Optimizer → Pareto Analyzer), copy-pasteable Quick Start (`profile`, `optimize`, `analyze`, `import-mobile`), link to the full technical report (`working/report/benchmark-report-v1.md`), and honest Limitations & Roadmap.
   - Keep every single claim, flag, and number 100% consistent with `benchmark-report-v1.md` and `working/benchmarks/raw/*.jsonl`.
5. **Ownership & hygiene:**
   - Only edit files inside `working/report/` (plus `agy-kit/STATUS.md` and your result file `agy-kit/tasks/012-phase5-report-charts-readme.result.md`). Do NOT touch `working/code/` or `working/benchmarks/`.

## Done when
- [ ] `working/report/generate_charts.py` runs cleanly (`python3 working/report/generate_charts.py`) with zero errors and reads all numbers dynamically from `working/benchmarks/raw/*.jsonl`
- [ ] All 5 charts generated as both `.svg` and high-DPI `.png` in `working/report/charts/v1/` and visually inspected for legibility/zero overlap
- [ ] `working/report/benchmark-report-v1.md` written with all verified 3-device findings, exact reproducible commands, primary-source citations, and all 4 checker-flagged methodological notes addressed
- [ ] `working/report/README-v1.md` written with portfolio polish, consistent numbers, Quick Start, and repo-root chart links
- [ ] Written `agy-kit/tasks/012-phase5-report-charts-readme.result.md` summarizing outputs, exact script run output, and verification checks
- [ ] Added `done:` line to `agy-kit/STATUS.md` and pinged lead (`agy-kit/bin/kit-ping lead`)

---

## Fix Round 1 (2026-12-28 · from `013-review-phase5-report-charts-readme.result.md`)

Address all 4 findings from `oo-checker` on the same `-v1` files, regenerate affected charts, visually re-inspect them, and append a `Fix Round 1` section to `agy-kit/tasks/012-phase5-report-charts-readme.result.md`:

1. **[Must fix] Fix 3 misquoted benchmark numbers in `working/report/benchmark-report-v1.md`:**
   - **Line 127 (`Qwen3-8B` GGUF CPU baseline):** Change `11.48 tok/s` (`9.3×` slower than GPU) to **`11.84 tok/s`** (**`9.0×`** slower than GPU), matching raw JSONL `ngl0` (`tg_tps_mean = 11.84`, `106.49 / 11.84 = 8.99×`).
   - **Line 182 (`Qwen3-8B` HF table — `bnb_4bit + quantized_fp8 KV`):** Change Load (s) from `5.58` to **`5.61`** (`load_time_s = 5.608`).
   - **Line 183 (`Qwen3-8B` HF table — `bnb_4bit + offloaded KV (CPU)`):** Change Decode from `36.91 ± 0.07` to **`36.91 ± 0.20`** (`tg_tps_stddev = 0.201`) and Load (s) from `5.54` to **`5.49`** (`load_time_s = 5.490`).
2. **[Should fix] Fix misleading strategy label placement in Chart 03 Panel A (`working/report/generate_charts.py` ~line 1008; `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.{svg,png}`):**
   - Currently `row["best_strat"]` is printed inline next to the grey `-fit on` baseline bar (e.g., `0.20 · -ngl 2 -ub 128`), which looks like the baseline config. Clearly separate them: label the grey bar with `-fit on` only, and place the winning strategy flags on the colored best bar or a clearly labeled `Best: ...` sub-line.
3. **[Should fix] Fix binary GiB unit conversions & KV-delta precision in `working/report/benchmark-report-v1.md`:**
   - **Line 190:** Change `15.9 GiB` to **`15.5 GiB`** (`15,867.82 MiB ÷ 1024`).
   - **Line 127:** Change `4.3 GiB` to **`4.2 GiB`** (`4,335.13 MiB ÷ 1024`).
   - **Line 42:** Change KV `q4_0` decode delta `-1.7%` to `-2.4%` to **`-1.5%` to `-2.3%`** (`8B`: `-1.5%`/`-2.1%`; `14B`: `-2.3%`/`-1.6%`), and note the `-ngl 32 → 34` jump on `Qwen3-32B` as **`5.52 tok/s`** (`r2-kv-promo-ngl-34`, `-t 8`), reaching **`5.54 tok/s`** with `-t 4` (`r2-t4`).
4. **[Small] Visual polish & dynamic metadata in `working/report/generate_charts.py` (Charts 01, 02, 05):**
   - **Chart 01 legend:** Add a vermilion swatch (`Optimized (Oversized Dense)`) matching `Qwen3-32B`, or make dense bars consistently blue.
   - **Chart 02 Panel A:** Adjust the `14B Best: 66.69 tok/s` callout leader line so it does not graze the `1` in `14B`.
   - **Chart 05:** Nudge label offsets or add crisp white text halos (`paint-order: stroke; stroke: #FFFFFF; stroke-width: 4px`) so `OLMoE-1B-7B (MoE)`, `Qwen3-14B (GGUF)`, `Qwen3-8B (HF NF4)`, and `Interactive reading speed (~10 tok/s)` don't cross dashed ceiling lines cleanly.
   - **Dynamic metadata:** Compute the model GiB strings in Charts 01 & 03, total run count (`101`) in Chart 02 footer, and VRAM ceiling (`12227`) in Chart 05 directly from the loaded JSONL records instead of static literals.
5. Re-run `python3 working/report/generate_charts.py`, visually re-inspect all updated PNGs (`chart-01`, `chart-02`, `chart-03`, `chart-05`), verify zero regressions in `README-v1.md`, append Fix Round 1 summary to `agy-kit/tasks/012-phase5-report-charts-readme.result.md`, log `done: 012-phase5-report-charts-readme (Fix Round 1)` in `agy-kit/STATUS.md`, and ping lead.
