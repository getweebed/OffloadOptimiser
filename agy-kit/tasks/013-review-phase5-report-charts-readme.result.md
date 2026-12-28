# 013 · Review Result: Phase 5 Charts, Technical Report & Portfolio README

**Reviewer:** `oo-checker` · **Date:** 2026-12-28 · **Brief:** `agy-kit/tasks/013-review-phase5-report-charts-readme.md`

## Independent Verification Summary

All Phase 5 deliverables in `working/report/` (`generate_charts.py`, all 5 `.svg` + `.png` chart pairs in `working/report/charts/v1/`, `benchmark-report-v1.md`, and `README-v1.md`) were audited independently **before** reading `agy-kit/tasks/012-phase5-report-charts-readme.result.md`. Verification cross-checked every plotted value, table cell, speedup multiplier, hardware spec, CLI flag, primary-source URL, and file link against `working/benchmarks/raw/*.jsonl`, `working/benchmarks/hardware-*.json`, `working/benchmarks/models-manifest*.json`, `working/benchmarks/iphone15-results.json`, `working/research/offload-taxonomy-v1.md`, and `working/code/src/offload_optimiser/cli.py`.

Overall execution quality is high (`README-v1.md` is spotless, charts are deterministic and high-resolution, privacy hygiene is clean, all CLI commands parse cleanly, and all 4 methodological disclosures from `011` are faithfully honored). However, **one Must fix finding** (three misquoted raw JSONL numbers in `benchmark-report-v1.md`) blocks `PASS` until corrected.

### Passed Checks (with proof)

1. **Deterministic Chart Generation & High-DPI Output:**
   - Imported `working/report/generate_charts.py` and executed all 5 chart builders into `/tmp/oo-chart-check` (without touching `working/report/`).
   - Every generated `.svg` and `.png` matched `working/report/charts/v1/` **byte-for-byte** (`sha256` match = `True` on all 10 files):
     - `chart-01-rtx5070-speedup-v1.png`: `2080×1240` (`355,760 B`), `.svg` (`12,865 B`)
     - `chart-02-rtx5070-pareto-v1.png`: `2200×1280` (`374,751 B`), `.svg` (`32,427 B`)
     - `chart-03-macbook-m2-8gb-v1.png`: `2200×1240` (`318,599 B`), `.svg` (`16,033 B`)
     - `chart-04-iphone15-mobile-v1.png`: `2160×1220` (`279,379 B`), `.svg` (`13,439 B`)
     - `chart-05-cross-device-overview-v1.png`: `2200×1300` (`400,749 B`), `.svg` (`18,518 B`)
   - All plotted throughput, VRAM, RSS, TTFT, error-bar, OOM-count, and speedup values are computed dynamically from `working/benchmarks/raw/*.jsonl` (229 records across 10 files / 12 `(device, model)` groups).
2. **Privacy & Hygiene Audit (from `011` Finding #1):**
   - Regex scan across all `.md`, `.py`, and `.svg` files in `working/report/` confirmed **zero** occurrences of the MacBook serial number, Hardware UUID, Provisioning UDID, or local user home paths.
3. **Methodological Disclosures (from `011` Findings #2–#4):**
   - **iPhone 15 TTFT & metadata:** `benchmark-report-v1.md` (lines 251–265), `README-v1.md` (line 37), and `chart-04-iphone15-mobile-v1.png` all explicitly report both Rep-1 cold TTFT (`1,131 ms` CPU, `469 ms` Metal f16, `315 ms` Metal q8_0) and 3-rep mean TTFT (`420` / `278` / `139 ms`) with PocketPal AI prompt/KV-cache reuse explained; `repetitions: 1` is footnoted on `SmolLM2-1.7B` and `Qwen3-4B`; `SmolLM2` `file_size_bytes: 0` is disclosed (and cleanly omitted from Chart 05's GiB X-axis while listed in the iPhone card and footer).
   - **MacBook Air M2 power states & 8B stop:** `benchmark-report-v1.md` Section 5.1 (lines 200–207) and `chart-03-macbook-m2-8gb-v1.png` accurately document exact power states per model (`1.7B` & `8B` battery; `4B` battery → AC; `OLMoE` AC) matching `working/benchmarks/raw/macbook-m2-8gb-session.log`, plus the clean `Qwen3-8B` stop after trial #22.
   - **OLMoE CLI accuracy:** `benchmark-report-v1.md` (lines 231, 237–241), `README-v1.md` (line 32), and `chart-03-macbook-m2-8gb-v1.png` all quote `-ngl all` without an erroneous `-ncmoe 0` flag, matching recorded `config.command`.
   - **Desktop VRAM baseline & PyTorch/HF honesty:** `benchmark-report-v1.md` (lines 59, 120, 190) honestly discloses the ~1.0–1.4 GiB Linux display compositor VRAM baseline and `llama.cpp` vs. `PyTorch/HF` trade-offs.
4. **CLI & Package Accuracy:**
   - Parsed all 8 `offload-opt` example commands from `README-v1.md` and `benchmark-report-v1.md` directly through `offload_optimiser.cli.build_parser().parse_args(...)`: **8/8 parsed cleanly** with zero errors.
   - Verified `pip install -e "working/code[telemetry]"` and `working/code[telemetry,pytorch,bnb,airllm]` match optional extras in `working/code/pyproject.toml` lines 12–18.
   - Verified exact `llama-completion` reproducible commands on `Qwen3-30B-A3B` (`r2-kv-promo-ncmoe22`), `Qwen3-32B` (`r2-t4`), and `OLMoE-1B-7B` (`r1-ub256`) against `config.command` in raw JSONL.
5. **Primary Sources & Links:**
   - All 9 primary-source URLs in `benchmark-report-v1.md` Section 9 (lines 333–341) match `working/research/offload-taxonomy-v1.md` verbatim, and verified facts are clearly separated from labeled engineering recommendations.
   - All **5/5** relative image links in `benchmark-report-v1.md` (relative to `working/report/`) and all **15/15** local markdown/image/badge links in `README-v1.md` (relative to repo root) resolve to existing files/directories on disk.
   - All headline metrics in `README-v1.md` match raw JSONL ground truth (`0` errors in `README-v1.md`).

---

## Findings

1. **[Must fix · owner: `oo-builder`] Three misquoted benchmark numbers in `working/report/benchmark-report-v1.md` (lines 127, 182, 183) contradict `working/benchmarks/raw/*.jsonl`.**
   - **Line 127 (`Qwen3-8B` GGUF CPU baseline):** Report states `Pure CPU (-ngl 0) measured **11.48 tok/s** (9.3× slower than GPU).`
     - **Ground truth** (`working/benchmarks/raw/linux-rtx5070-qwen3-8b-gguf.jsonl`, `run_id` ending `ngl0`): `tg_tps_mean = 11.84` tok/s (`106.49 / 11.84 = 8.99×`, i.e., **9.0×** slower than GPU). Digits `84` were transposed to `48`, propagating into `9.3×`.
   - **Line 182 (`Qwen3-8B` HF table — `bnb_4bit + quantized_fp8 KV`):** Report lists Load (s) as `5.58`.
     - **Ground truth** (`working/benchmarks/raw/linux-rtx5070-qwen3-8b-hf.jsonl`, `run_id` ending `r1-kv-quantized_fp8`): `load_time_s = 5.608` (**`5.61 s`**).
   - **Line 183 (`Qwen3-8B` HF table — `bnb_4bit + offloaded KV (CPU)`):** Report lists Decode as `36.91 ± 0.07` and Load (s) as `5.54`.
     - **Ground truth** (`working/benchmarks/raw/linux-rtx5070-qwen3-8b-hf.jsonl`, `run_id` ending `r1-kv-offloaded`): `tg_tps_stddev = 0.201` (**`36.91 ± 0.20`**) and `load_time_s = 5.490` (**`5.49 s`**).

2. **[Should fix · owner: `oo-builder`] Misleading strategy label placement in Chart 03 Panel A (`working/report/generate_charts.py` line 1008; `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.{svg,png}`).**
   - Visually inspecting `chart-03-macbook-m2-8gb-v1.png` Panel A shows the winning strategy flags (`row["best_strat"]`) printed inline immediately after the **grey baseline (`Default -fit on`) bar**: e.g., `0.20 · -ngl 2 -ub 128` and `5.00 · -ngl all KV q8_0 -lm none -ub 256`.
   - Readers scanning the grey bar can easily misread `-ngl 2 -ub 128` or `-ngl all KV q8_0 -lm none -ub 256` as the configuration that produced `0.20` or `5.00 tok/s`, whereas those are the **winning** flags for the colored bar above (`2.01` and `30.46 tok/s`). Clearly separating the winning config label (e.g., `5.00 (-fit on)` on the grey bar and placing `Best: -ngl all KV q8_0 -lm none -ub 256` on a dedicated sub-line or next to the colored bar) removes the ambiguity.

3. **[Should fix · owner: `oo-builder`] Minor GiB/GB unit conversions and KV-delta range precision in `working/report/benchmark-report-v1.md` (lines 42, 127, 190).**
   - **Line 190:** States `15.9 GiB less host RAM` (`16,790.76 - 922.94 = 15,867.82 MiB`), which equals **`15.5 GiB`** (binary, `÷ 1024`) rather than `15.9 GiB` (decimal `÷ 1000`).
   - **Line 127:** States `reducing host RSS by 4.3 GiB` (`5,258.07 - 922.94 = 4,335.13 MiB`), which equals **`4.2 GiB`** (`4,335 MiB`, `÷ 1024`).
   - **Line 42:** States `q4_0` KV cost `-1.7%` to `-2.4%` decode on `Qwen3-8B` and `Qwen3-14B`; actual 3-rep `r*-kv-q4_0` vs `r*-verify-base` deltas are **`-1.5%` to `-2.3%`** (`8B`: `-1.5%` / `-2.1%`; `14B`: `-2.3%` / `-1.6%`). In the same sentence, `-ngl 32 → 34` on `Qwen3-32B` jumped from `5.19` (`r2-kv-q4_0`, `-t 8`) to `5.52 tok/s` (`r2-kv-promo-ngl-34`, `-t 8`) and `5.54 tok/s` with `-t 4` (`r2-t4`) — noting `5.52` (and `5.54` with `-t 4`) makes the causal jump exact.

4. **[Small · owner: `oo-builder`] Minor chart visual polish & residual hardcoded metadata literals in `working/report/generate_charts.py` (Charts 01, 02, 05).**
   - **Chart 01 legend (`generate_charts.py` lines 488, 532–537):** `Qwen3-32B (Dense)` is rendered in vermilion (`#D55E00`), while the legend only includes blue for `Optimized (Dense)`. Add a vermilion swatch (`Optimized (Oversized Dense)`) or keep dense bars blue.
   - **Chart 02 Panel A (`generate_charts.py` lines 751–760):** The thin blue callout leader line for `14B Best: 66.69 tok/s` grazes the `1` in `14B` when going up-right.
   - **Chart 05 (`generate_charts.py` lines 1243, 1247, 1248, 1324):** Labels `OLMoE-1B-7B (MoE) (30.5)`, `Qwen3-14B (GGUF) (66.7)`, `Qwen3-8B (HF NF4) (41.5)`, and `Interactive reading speed (~10 tok/s)` cross vertical dashed memory-ceiling lines (`8 GB` / `12 GB`). Still legible, but nudging offsets or adding crisp white text halos would clean them up completely.
   - **Residual static metadata strings in `generate_charts.py`:** Model GiB strings in Chart 1 `meta` (lines 449, 458, 467, 476, 485) and Chart 3 `models` (lines 908–911), `"101 total runs"` in Chart 2 footer (line 626), and `12227` in Chart 5 ceiling (line 1343) are currently accurate static literals rather than computed from the loaded JSONL records.

---

## What Could Not Be Checked

- **Live GitHub web rendering:** Verified all local relative paths on disk (`benchmark-report-v1.md` from `working/report/`, `README-v1.md` from repo root), but could not preview live GitHub Markdown/badge/image rendering until promoted to root `README.md` and pushed.
- **External URL live HTTP checks:** Confirmed all 9 primary-source URLs in `benchmark-report-v1.md` match the verified URLs in `working/research/offload-taxonomy-v1.md` verbatim, without re-fetching all 9 remote web pages during this review pass.

---

**Verdict:** FAIL
**Reviewed:** `working/report/generate_charts.py`, `working/report/charts/v1/chart-01-rtx5070-speedup-v1.svg`, `working/report/charts/v1/chart-01-rtx5070-speedup-v1.png`, `working/report/charts/v1/chart-02-rtx5070-pareto-v1.svg`, `working/report/charts/v1/chart-02-rtx5070-pareto-v1.png`, `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.svg`, `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.png`, `working/report/charts/v1/chart-04-iphone15-mobile-v1.svg`, `working/report/charts/v1/chart-04-iphone15-mobile-v1.png`, `working/report/charts/v1/chart-05-cross-device-overview-v1.svg`, `working/report/charts/v1/chart-05-cross-device-overview-v1.png`, `working/report/benchmark-report-v1.md`, `working/report/README-v1.md`
