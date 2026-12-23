# iPhone 15 (6 GB RAM, A16 Bionic) PocketPal AI Benchmark Checklist

Target device: **iPhone 15** (Apple A16 Bionic — 6-core CPU / 5-core GPU, 6 GB unified RAM).  
Runtime: **PocketPal AI** (App Store, **v1.13.1+** recommended — includes `increased-memory-limit` and `extended-virtual-addressing` entitlements per `pocketpal-ai` PR #651).

> **Zero invented numbers:** Record only what PocketPal AI actually displays on your iPhone 15. Leave unrun optional entries as `"status": "skip"` in your JSON file.

---

## 1. Pre-Flight Setup on iPhone 15

1. **Check versions & record them in your results JSON:**
   - **iOS version:** Settings → General → About → iOS Version (e.g., `iOS 18.x`).
   - **PocketPal AI version:** PocketPal AI → Settings / About (confirm `>= 1.13.1`).
2. **Consistent thermal & power state:**
   - **Unplug from charger** (`power_state: "battery"`, starting battery `>= 50%`) to avoid charging heat skewing sustained decode speed.
   - Turn **Low Power Mode OFF**.
   - **Swipe closed** heavy background apps (Safari tabs, camera, games, social apps) so iOS gives PocketPal maximum Jetsam headroom.
   - Remove thick insulated phone cases if convenient, and let the phone cool to room temperature before starting.
3. **Enable PocketPal AI performance stats:**
   - In PocketPal AI Settings, ensure **Show performance metrics / timings** (tok/s, TTFT / time to first token, prompt eval) is enabled so every reply prints timing stats beneath the message.

---

## 2. Models to Download in PocketPal AI (3 Core + 1 Optional)

All 4 models are **ungated Apache-2.0**. Search for them in PocketPal AI's Hugging Face model browser and select **`Q4_K_M`**:

| # | Model | Suggested HF Repo (search in PocketPal) | Architecture | Role in Phase 4b |
|---|---|---|---|---|
| 1 | **`Qwen3-1.7B`** (`Q4_K_M`) | `Qwen/Qwen3-1.7B-GGUF` *(or `ggml-org/Qwen3-1.7B-GGUF` / `unsloth/Qwen3-1.7B-GGUF`)* | Dense (1.7B) | Fast baseline; compares Metal GPU vs CPU-only vs `q8_0` KV cache |
| 2 | **`SmolLM2-1.7B-Instruct`** (`Q4_K_M`) | `HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF` *(or `bartowski/SmolLM2-1.7B-Instruct-GGUF`)* | Dense (1.7B) | Cross-architecture 1.7B check (Llama-style dense) |
| 3 | **`Qwen3-4B`** (`Q4_K_M`) | `Qwen/Qwen3-4B-GGUF` *(or `unsloth/Qwen3-4B-GGUF`)* | Dense (4B) | **6 GB Jetsam ceiling stress test:** tests `ctx=2048 f16` vs `ctx=1024 q4_0` KV + `mmap` |
| 4 *(Optional)* | **`OLMoE-1B-7B-0125-Instruct`** (`Q4_K_M`) | `allenai/OLMoE-1B-7B-0125-Instruct-GGUF` | MoE (7B total / ~1B active) | **Extreme MoE ceiling test** — likely pushes against/past iOS 6 GB Jetsam limit |

*(Note exact repo ID and exact `.gguf` filename shown in PocketPal AI when you download each model so they match your JSON record.)*

---

## 3. Standardized Prompt & Decoding Settings

### Decoding settings (set for EVERY run)
- **Temperature:** `0.0` (greedy / deterministic)
- **Top-K:** `1` (if exposed; otherwise lowest value with `temp = 0.0`)
- **Max output tokens (`n_predict` / `max_tokens`):** `128`
- **Qwen3 thinking/reasoning mode:** Set **Enable Thinking = OFF** (or prepend `/no_think` on the first line if your PocketPal version does not expose a thinking toggle) so Qwen3 does not spend its 128 tokens inside hidden `<think>` tags. Record whichever method you used in `notes`.

### Standardized prompt (copy-paste into a fresh chat for each trial)
Use this exact prompt (matches `OffloadOptimiser`'s `WorkloadSpec.prompt_text` used on Linux PC and MacBook Air M2; ~60 tokens per block — paste **1×** for short prompt or **2×** if targeting ~128 prompt tokens, and record the actual `n_prompt` token count shown in PocketPal's stats):

```text
Explain how memory hierarchy, virtual memory paging, PCIe bandwidth, and GPU tensor offloading interact when executing large transformer language models on consumer hardware. Cover prefill compute bottlenecks, autoregressive decode memory bandwidth limits, KV cache growth with context length, and practical trade-offs between quantization and layer-wise CPU offloading.
```

*(If PocketPal displays exact prompt tokens, write that integer into `n_prompt` in your results JSON. If you start a fresh chat for every repetition, KV cache depth `n_depth` stays `0`.)*

---

## 4. Exact Test Matrix (PocketPal AI Settings)

For each row below: **load the model → send 1 short warmup ("Hi") → start a fresh chat → run 3 repetitions** of the standardized prompt, waiting **30–60 seconds** between configurations (and **60 seconds** between models) so the phone cools down.

| Run | Model | Metal GPU (`n_gpu_layers`) | Context (`n_ctx`) | KV Cache (`ctk`/`ctv`) | `mmap` | What It Tests |
|---:|---|---|---:|---|---|---|
| **1** | `Qwen3-1.7B` Q4_K_M | **ON (`99`/all)** | `2048` | `f16` / `f16` | **ON** | Primary iPhone 15 Metal baseline |
| **2** | `Qwen3-1.7B` Q4_K_M | **OFF (`0` / CPU)** | `2048` | `f16` / `f16` | **ON** | CPU-only baseline (measures A16 Metal speedup) |
| **3** | `Qwen3-1.7B` Q4_K_M | **ON (`99`/all)** | `2048` | `q8_0` / `q8_0` | **ON** | KV-cache quantization speed/memory trade-off |
| **4** | `SmolLM2-1.7B-Instruct` Q4_K_M | **ON (`99`/all)** | `2048` | `f16` / `f16` | **ON** | Cross-architecture 1.7B Metal comparison |
| **5** | `Qwen3-4B` Q4_K_M | **ON (`99`/all)** | `2048` | `f16` / `f16` | **ON** | **Jetsam ceiling stress #1** (default KV & 2K ctx) |
| **6** | `Qwen3-4B` Q4_K_M | **ON (`99`/all)** | `1024` | `q4_0` / `q4_0` | **ON** | **Jetsam mitigation** (halved ctx + 4-bit KV) |
| **7 *(opt)*** | `Qwen3-4B` Q4_K_M | **ON (`99`/all)** | `1024` | `q8_0` / `q8_0` | **OFF** | Tests whether disabling `mmap` triggers Jetsam on 6 GB iOS |
| **8 *(opt)*** | `OLMoE-1B-7B-0125-Instruct` Q4_K_M | **ON (`99`/all)** | `1024` | `q4_0` / `q4_0` | **ON** | Optional extreme MoE stress test |

### What to record per run
- **`tg_tps_samples`**: decode speed (tok/s) for each of the 3 repetitions, e.g. `[x.x, y.y, z.z]` *(also watch if Rep 3 is noticeably slower than Rep 1 — note thermal throttling in `notes`!)*.
- **`pp_tps_samples`**: prompt processing speed (tok/s) if displayed (otherwise leave `[]`).
- **`ttft_ms_samples`**: time-to-first-token in milliseconds (`seconds × 1000`) for each rep if displayed.
- **`load_time_s`**: rough stopwatch seconds from tapping Load until model is ready (optional, `null` if not timed).
- **`peak_rss_mb`**: memory reported by PocketPal (if shown) or from iOS `JetsamEvent` crash log (`null` if unavailable).
- **`notes`**: starting/ending battery %, whether chassis felt warm, any thermal drop from Rep 1 → Rep 3, and how Qwen3 thinking was disabled.

---

## 5. Recording Jetsam / OOM Kills

If PocketPal AI **instantly vanishes to the iOS Home Screen** while loading a model (e.g., `Qwen3-4B` or `OLMoE`) or mid-generation:

1. **That IS a real, valuable benchmark result!** Do NOT omit it — record:
   - `"status": "jetsam_kill"`
   - `"error_message"`: e.g. `"iOS Jetsam terminated PocketPal AI during model load"` (or `"during prefill"` / `"at ~40 generated tokens"`).
   - Leave unmeasured speeds as `[]` / `null`.
2. **Optional — capture exact Jetsam peak memory from iOS Analytics:**
   - Open iOS **Settings → Privacy & Security → Analytics & Improvements → Analytics Data**.
   - Search for **`JetsamEvent`** matching the timestamp of the crash.
   - Look for the `PocketPal` entry (`"largestProcess"` / `"rpages"`). Multiply `rpages × 16384 / (1024 * 1024)` (iOS uses 16 KiB pages on A16) to get exact `peak_rss_mb`, and note the exact `rpages` value in `notes`.

---

## 6. Importing Results into Schema v1.0 JSONL

1. Copy the template to a working results file (keep the template untouched):
   ```bash
   cp working/benchmarks/iphone15-results-template.json working/benchmarks/iphone15-results.json
   ```
2. Edit `working/benchmarks/iphone15-results.json`:
   - Fill in `device.os_version` (exact iOS version) and `defaults.tool_version` (exact PocketPal AI version).
   - Fill in your real measurements for each completed run and change `"status"` from `"pending"` to `"ok"` (or `"jetsam_kill"` / `"error"`).
   - Set any optional run you did **not** execute to `"status": "skip"`.
3. Import and strictly validate into schema v1.0 JSONL (using `--replace` so re-importing after edits never creates duplicate lines):
   ```bash
   ./working/benchmarks/.venv/bin/offload-opt import-mobile \
     --from-json working/benchmarks/iphone15-results.json \
     --output working/benchmarks/raw/iphone-15-pocketpal.jsonl \
     --replace
   ```
   *(Zero-dependency fallback if `working/benchmarks/.venv` has not been created yet: replace `./working/benchmarks/.venv/bin/offload-opt` with `PYTHONPATH=working/code/src python3 -m offload_optimiser`.)*
   *(The importer automatically rejects any entry still left as `"pending"`, any unfilled `<fill ...>` placeholders in `os_version`/`tool_version`, or any `"ok"` entry missing throughput metrics; computes multi-rep mean & stddev; writes crash-safe schema v1.0 JSONL; and validates every record.)*
4. Generate the iPhone 15 Pareto summary and verify strict schema loading:
   ```bash
   ./working/benchmarks/.venv/bin/offload-opt analyze working/benchmarks/raw/iphone-15-pocketpal.jsonl \
     --format markdown --all-runs \
     > working/benchmarks/summary-iphone-15.md

   ./working/benchmarks/.venv/bin/offload-opt analyze working/benchmarks/raw/iphone-15-pocketpal.jsonl \
     --format json \
     > working/benchmarks/summary-iphone-15.json
   ```
   *(Again, substitute `PYTHONPATH=working/code/src python3 -m offload_optimiser` if running without `working/benchmarks/.venv`.)*
5. Commit and push your filled JSON, raw JSONL, and summary files back to the repo!
