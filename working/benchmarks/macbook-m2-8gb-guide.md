# MacBook Air M2 (8 GB) Quickstart Guide — Phase 4b

Target hardware: **MacBook Air, Apple M2, 8 GB Unified RAM, macOS 27.3 (Golden Gate)**.  
All 4 models (`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `OLMoE-1B-7B-0125-Instruct`, all `Q4_K_M` GGUF) are ungated Apache-2.0 and run via `llama.cpp` Metal.

---

## 1. Prerequisites (one-time setup)

1. **Disk space:** ~14–15 GiB free (models are downloaded into `working/benchmarks/models/`, which is gitignored).
2. **Install `llama.cpp` and Python 3.12 via Homebrew:**
   ```bash
   brew install llama.cpp python@3.12
   llama-completion --version
   ```
   *(If `llama-completion` is not in your PATH, ensure `/opt/homebrew/bin` is on PATH — the runner script adds it automatically.)*

---

## 2. Pre-Run Prep (important on 8 GB fanless M2 Air)

- **Close heavy apps** (browsers, Electron apps, Docker, IDEs) so macOS leaves maximum free unified memory (~4.5–5.5 GiB available) before starting.
- **Power:** Plug into **AC power** for consistent baseline runs (or leave unplugged if deliberately testing battery — the script automatically logs `pmset -g batt` before/after each model and in every JSONL record).
- **Cooling:** Place the MacBook Air on a hard, flat surface (fanless chassis). The script pauses **25 seconds** between models for thermal recovery.
- **Do NOT change `sysctl iogpu.wired_limit_mb`** for the baseline run — keep stock macOS 27.3 unified-memory limits so the results reflect real out-of-the-box behavior.

---

## 3. Clone / Pull & Run

```bash
# If you haven't cloned yet:
# git clone <your-repo-url> OffloadOptimiser && cd OffloadOptimiser

# Otherwise, pull the latest Phase 4b kit:
git pull

# 1. Fast sanity check (no downloads, no inference):
./working/benchmarks/run-macbook-m2-8gb.sh --dry-run

# 2. Run the full 4-model suite (~20–45 min depending on download speed & 8B swap/CPU runs):
./working/benchmarks/run-macbook-m2-8gb.sh
```

### Useful Options

```bash
# Run a subset of models first (e.g., fast baselines before 8B/MoE stress tests):
./working/benchmarks/run-macbook-m2-8gb.sh --models qwen3-1.7b,qwen3-4b

# Then run the heavy 8 GB ceiling models:
./working/benchmarks/run-macbook-m2-8gb.sh --models qwen3-8b,olmoe-1b-7b

# Longer thermal cooldown (e.g., 45 seconds between models):
./working/benchmarks/run-macbook-m2-8gb.sh --cooldown 45

# Reuse already-downloaded GGUFs without touching Hugging Face:
./working/benchmarks/run-macbook-m2-8gb.sh --skip-download

# Start clean (deletes existing macbook-m2-8gb-*.jsonl for selected models before re-running):
./working/benchmarks/run-macbook-m2-8gb.sh --fresh
```

---

## 4. What Gets Generated

| File | Tracked in Git? | Contents |
|---|---|---|
| `working/benchmarks/hardware-macbook-m2-8gb.json` | Yes | Structured `offload-opt profile` output |
| `working/benchmarks/hardware-macbook-m2-8gb-system.txt` | Yes | Exact `sw_vers`, `system_profiler SPHardwareDataType`, `sysctl`, `pmset -g batt`, `llama-completion --version` |
| `working/benchmarks/models-manifest-macbook.json` | Yes | Exact HF repo ID, commit SHA, filename, URL, byte size, and SHA-256 of each downloaded GGUF |
| `working/benchmarks/raw/macbook-m2-8gb-*.jsonl` | Yes | Crash-safe schema v1.0 raw benchmark runs (one JSONL per model) |
| `working/benchmarks/raw/macbook-m2-8gb-session.log` | Yes | Timestamps + AC/battery state before/after each model |
| `working/benchmarks/summary-macbook-m2-8gb.{md,json}` | Yes | Combined Pareto analysis & all-runs table |
| `working/benchmarks/models/` & `working/benchmarks/.venv/` | **No (gitignored)** | Large GGUF weights and local Python venv |

---

## 5. Push Results Back

Verify only the lightweight benchmark outputs (no `.gguf` files or `.venv/`) are staged, then commit and push:

```bash
git status
git add \
  working/benchmarks/hardware-macbook-m2-8gb.json \
  working/benchmarks/hardware-macbook-m2-8gb-system.txt \
  working/benchmarks/models-manifest-macbook.json \
  working/benchmarks/raw/macbook-m2-8gb-*.jsonl \
  working/benchmarks/raw/macbook-m2-8gb-session.log \
  working/benchmarks/summary-macbook-m2-8gb.md \
  working/benchmarks/summary-macbook-m2-8gb.json

git commit -m "Add Phase 4b MacBook Air M2 (8 GB) benchmark results"
git push
```

---

## 6. Quick Troubleshooting

- **`llama-completion: command not found`**: run `brew install llama.cpp` and verify `ls /opt/homebrew/bin/llama-*`.
- **8B or OLMoE hits Metal OOM / heavy swap**: this is expected on 8 GB unified memory! `offload-opt` catches Metal allocation failures (`oom_vram`) and binary-searches down to the highest stable `-ngl` / `-ncmoe` split automatically. Each trial is flushed to JSONL immediately (`fsync`) so prior runs are never lost.
- **High memory pressure warning**: quit other apps and re-run just that model with `--models qwen3-8b --fresh`.
