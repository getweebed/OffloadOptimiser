# 014 · Review Result: Phase 5 Charts, Technical Report & Portfolio README (Round 2)

**Reviewer:** `oo-checker` · **Date:** 2026-12-28 · **Brief:** `agy-kit/tasks/014-review-phase5-report-charts-readme-r2.md`

## Independent Verification Summary

All Phase 5 deliverables in `working/report/` (`generate_charts.py`, all 5 `.svg` + `.png` chart pairs in `working/report/charts/v1/`, `benchmark-report-v1.md`, and `README-v1.md`) were inspected independently **before** reading the Fix Round 1 summary in `agy-kit/tasks/012-phase5-report-charts-readme.result.md`. Every Fix Round 1 item from `013-review-phase5-report-charts-readme.result.md` has been resolved accurately with **zero regressions** and **zero remaining Must fix / Should fix / Small items**.

### Verification of All 4 Fix Round 1 Items (With Proof)

1. **Finding #1 (Must fix — 3 misquoted raw JSONL numbers in `working/report/benchmark-report-v1.md`) — VERIFIED FIXED:**
   - **Line 127 (`Qwen3-8B` GGUF CPU baseline):** Now reads `Pure CPU (-ngl 0) measured **11.84 tok/s** (9.0× slower than GPU).` Verified against `working/benchmarks/raw/linux-rtx5070-qwen3-8b-gguf.jsonl` (`ngl0`: `tg_tps_mean = 11.84`; `106.49 / 11.84 = 8.994×`).
   - **Line 182 (`Qwen3-8B` HF table — `bnb_4bit + quantized_fp8 KV`):** Load (s) now reads `5.61`. Verified against `working/benchmarks/raw/linux-rtx5070-qwen3-8b-hf.jsonl` (`r1-kv-quantized_fp8`: `load_time_s = 5.608`).
   - **Line 183 (`Qwen3-8B` HF table — `bnb_4bit + offloaded KV (CPU)`):** Decode now reads `36.91 ± 0.20` and Load (s) reads `5.49`. Verified against `r1-kv-offloaded` (`tg_tps_mean = 36.914`, `tg_tps_stddev = 0.199`, `load_time_s = 5.490`).
2. **Finding #2 (Should fix — Chart 03 Panel A baseline vs. winning strategy label separation) — VERIFIED FIXED:**
   - Visually inspected `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.png` (`2200×1240`) at high resolution via `read_file` and checked `working/report/generate_charts.py` lines 1019–1031.
   - Grey baseline bars are now labeled strictly with `-fit on` (`14.96 (-fit on)`, `8.92 (-fit on)`, `0.20 (-fit on)`, `5.00 (-fit on)`), and winning configs sit on a dedicated bottom sub-line with a bold color-matched `Best:` prefix (`Best: -ngl all KV q8_0 -ub 256`, `Best: -ngl all`, `Best: -ngl 2 -ub 128`, `Best: -ngl all KV q8_0 -lm none -ub 256`). Zero ambiguity or overlap.
3. **Finding #3 (Should fix — binary GiB conversions, KV-delta precision, and `18.40 GiB` consistency) — VERIFIED FIXED:**
   - `working/report/benchmark-report-v1.md` line 190: `15.5 GiB less host RAM` (`16,790.76 - 922.94 = 15,867.82 MiB ÷ 1024 = 15.496 GiB`).
   - `working/report/benchmark-report-v1.md` line 127: `reducing host RSS by **4.2 GiB**` (`5,258.07 - 922.94 = 4,335.13 MiB ÷ 1024 = 4.234 GiB`).
   - `working/report/benchmark-report-v1.md` line 42: `cost -1.5% to -2.3% decode` (verified 3-rep `f16 → q4_0` deltas: `8B r1 -1.48%`, `8B r2 -2.13%`, `14B r1 -2.25%`, `14B r2 -1.62%`), and `-ngl 32 → 34` progression on `Qwen3-32B` explicitly traces `5.19` (`r2-kv-q4_0`, `-t 8`) → `5.52 tok/s` (`r2-kv-promo-ngl-34`, `-t 8`) and `5.54 tok/s` (`r2-t4`, `-t 4`).
   - `18.40 GiB` consistency verified across `benchmark-report-v1.md` (lines 28, 41, 156; 3-decimal `18.405 GiB` in Table 2 line 80), `README-v1.md` (line 28), and `chart-01-rtx5070-speedup-v1.{svg,png}` (`19,762,149,024 B ÷ 1024³ = 18.404936 GiB`). Zero residual `18.41` occurrences.
4. **Finding #4 (Small — visual polish & dynamic metadata in `working/report/generate_charts.py`) — VERIFIED FIXED:**
   - **Chart 01 (`chart-01-rtx5070-speedup-v1.png`, `2080×1240`):** Visually confirmed balanced 5-swatch header legend now includes vermilion `Optimized (Oversized Dense)` matching `Qwen3-32B`.
   - **Chart 02 (`chart-02-rtx5070-pareto-v1.png`, `2200×1280`):** Visually confirmed Panel A `14B Best: 66.69 tok/s` callout (`anchor="end"` at `(9700, 14.5)`) connects cleanly to its marker with zero leader-line graze.
   - **Chart 04 (`chart-04-iphone15-mobile-v1.png`, `2160×1220`):** Visually re-confirmed clean, zero regressions.
   - **Chart 05 (`chart-05-cross-device-overview-v1.png`, `2200×1300`):** Visually confirmed crisp white SVG halos (`paint-order: stroke; stroke: #FFFFFF; stroke-width: 4.5`) cleanly separate `OLMoE-1B-7B (MoE) (30.5)`, `Qwen3-14B (GGUF) (66.7)`, `Qwen3-8B (rescue) (2.0)`, and `Interactive reading speed (~10 tok/s)` from dashed memory-ceiling lines, and `Qwen3-8B (HF NF4) (41.5)` sits cleanly in open whitespace to the right of its marker.
   - **Dynamic metadata extraction (`generate_charts.py`):** Verified `model_size_gib(recs)` drives GiB labels in Charts 01–03, `total_pareto_runs` (`101`) and `vram_total` (`12,227 MiB`) are computed from loaded JSONL in Chart 02, and `ip_mem_gib`/`mb_mem_gib`/`rtx_vram_gib` (`6`/`8`/`12` GB) ceilings are computed dynamically in Chart 05.

### Regression & Determinism Checks (All Passed)

- **Byte-for-byte Chart Determinism:** Imported `working/report/generate_charts.py`, redirected `OUT_DIR` to `/tmp/oo-chart-check-r2` (without modifying `working/report/`), regenerated all 5 `.svg` + `.png` pairs from `working/benchmarks/raw/*.jsonl` (229 records / 12 groups), and verified **10/10 byte-for-byte SHA-256 matches** against `working/report/charts/v1/`:
  - `chart-01-rtx5070-speedup-v1.{svg,png}`: `13,111 B` / `357,609 B` (`2080×1240`) — exact match
  - `chart-02-rtx5070-pareto-v1.{svg,png}`: `32,423 B` / `373,872 B` (`2200×1280`) — exact match
  - `chart-03-macbook-m2-8gb-v1.{svg,png}`: `17,305 B` / `327,720 B` (`2200×1240`) — exact match
  - `chart-04-iphone15-mobile-v1.{svg,png}`: `13,439 B` / `279,379 B` (`2160×1220`) — exact match
  - `chart-05-cross-device-overview-v1.{svg,png}`: `20,122 B` / `425,429 B` (`2200×1300`) — exact match
- **Privacy & Hygiene Audit:** Regex scan across all `.md`, `.py`, and `.svg` files in `working/report/` confirmed **0 hits** for MacBook serial, Hardware UUID, Provisioning UDID, or local user home paths.
- **Link Resolution & CLI Validation:** All `5/5` relative image links in `benchmark-report-v1.md`, all `11/11` body/image local links plus `4/4` badge targets in `README-v1.md` resolve on disk, and all `8/8` `offload-opt` example CLI commands parse cleanly via `offload_optimiser.cli.build_parser()`.

---

## Findings

None. All 4 findings from Round 1 (`013`) are resolved with zero regressions.

---

## What Could Not Be Checked

- **Live GitHub web rendering:** Verified all local relative file, badge, and image paths on disk (`benchmark-report-v1.md` from `working/report/`, `README-v1.md` from repo root), but live GitHub Markdown rendering cannot be previewed until promoted to root `README.md` and pushed.
- **External URL live HTTP checks:** Primary-source URLs in `benchmark-report-v1.md` Section 9 remain unchanged from Round 1 (verified verbatim against `working/research/offload-taxonomy-v1.md`) and were not re-fetched over HTTP in this round.

---

**Verdict:** PASS
**Reviewed:** `working/report/generate_charts.py`, `working/report/charts/v1/chart-01-rtx5070-speedup-v1.svg`, `working/report/charts/v1/chart-01-rtx5070-speedup-v1.png`, `working/report/charts/v1/chart-02-rtx5070-pareto-v1.svg`, `working/report/charts/v1/chart-02-rtx5070-pareto-v1.png`, `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.svg`, `working/report/charts/v1/chart-03-macbook-m2-8gb-v1.png`, `working/report/charts/v1/chart-04-iphone15-mobile-v1.svg`, `working/report/charts/v1/chart-04-iphone15-mobile-v1.png`, `working/report/charts/v1/chart-05-cross-device-overview-v1.svg`, `working/report/charts/v1/chart-05-cross-device-overview-v1.png`, `working/report/benchmark-report-v1.md`, `working/report/README-v1.md`
**Fingerprint:** d717099efa05c5b6f1d292ea211d9099731641864ace6cdfb76cd430797273c7  working/report/benchmark-report-v1.md
**Fingerprint:** 24b0e781fea04f83832978e00973c9b94bd849ab8c8cd9134e83f0c387cf2d25  working/report/README-v1.md
**Fingerprint:** 21fc038386df0d21407b2811228a627e4c4d118b74c3b503a771e822f3c92e3c  working/report/charts/v1/chart-01-rtx5070-speedup-v1.png
**Fingerprint:** 04788298af355dab61a3ffa0f333f173b3fd037525f7202f1c29a16218f739de  working/report/charts/v1/chart-02-rtx5070-pareto-v1.png
**Fingerprint:** 86afd465fb1d8347dd4b7463b21fd108311dc4272aa3745ca22b46b751bbbdf9  working/report/charts/v1/chart-03-macbook-m2-8gb-v1.png
**Fingerprint:** b480aaf14289de799ada4375ab2e8c3b393f58fe8c724d2ba6aaf5ba93e39a53  working/report/charts/v1/chart-04-iphone15-mobile-v1.png
**Fingerprint:** 1d25b5b318e7c5e3730e980cbaec03aa995457e3f8c31e85b5288b95f6e7dbf0  working/report/charts/v1/chart-05-cross-device-overview-v1.png
**Fingerprint:** b367ad86ba20dd9243d9a242a42fb62656c101d66fe43fdd6541fe906d2313d4  working/report/charts/v1/chart-01-rtx5070-speedup-v1.svg
**Fingerprint:** b2703f14f79a9adf4f766bb7614f1e8a77478569fdb401e3f5b7855bf688bf23  working/report/charts/v1/chart-02-rtx5070-pareto-v1.svg
**Fingerprint:** 536302fecc987017a15b4c9e34cce73a2d86c4e32fc77b22677dcbf48d09f639  working/report/charts/v1/chart-03-macbook-m2-8gb-v1.svg
**Fingerprint:** 1acdaccaed0572a53cda823d3e1899025c2bb7bf02a67d465f35bb283544b3e0  working/report/charts/v1/chart-04-iphone15-mobile-v1.svg
**Fingerprint:** 3d407f235571544f8673f1d0b13f3ec044a9ce12d779549e371bee37c7fff574  working/report/charts/v1/chart-05-cross-device-overview-v1.svg
**Fingerprint:** 86b23ac1511e7a4740e2a37af108fc352d21c1a712cecb8be846d004f3d34c2d  working/report/generate_charts.py
