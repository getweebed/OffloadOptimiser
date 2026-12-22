# Plan: OffloadOptimiser

**Status:** APPROVED (2026-12-22)

*(Written by the lead with the user during planning. Changes only with the user's approval.)*

## 1. Goal
Build **OffloadOptimiser**, a portfolio showcase tool for local AI optimization on constrained hardware (small GPUs, 8–16 GB RAM laptops, phones, and single-board computers). The tool runs local AI models that exceed a GPU's memory, systematically tries every known offload method, and finds the most efficient setup for each model and machine.

**Finished looks like:**
1. A working **CLI tool + auto-benchmarking & optimizer engine** that detects hardware, tests viable offload strategies, measures real performance (tokens/s, TTFT, peak VRAM/RAM, stability), and recommends/outputs the best configuration.
2. A **technical write-up / benchmark report with charts** and a polished portfolio **GitHub `README.md`** backed by real, reproducible benchmarks across the user's hardware.

## 2. Scope
- **In:**
  - **`llama.cpp` backend:** partial GPU layer offload (`-ngl`), MoE expert CPU offload (`-ot` / `--cpu-moe`), KV-cache quantization, `mmap`/`mlock`, flash attention, split modes, batch/ubatch and thread tuning, plus Apple Silicon and mobile/ARM notes.
  - **`PyTorch / HuggingFace` backend:** `accelerate` (`device_map`, GPU/CPU/disk offload), `bitsandbytes` (4-bit/8-bit + CPU offload), AirLLM-style layer-by-layer streaming, and any other verified offload methods identified in research.
  - **Real hardware benchmarks** on the user's three devices:
    - **Linux PC:** Ryzen 7 7800X3D, RTX 5070 12 GB VRAM, 32 GB RAM (2×16 GB)
    - **MacBook:** 8 GB unified RAM, M2 (exact specs TBC)
    - **Phone:** iPhone 15 (6 GB RAM, A16 Bionic)
  - Automated tests, reproducible benchmark scripts, charts, technical report, and portfolio `README.md`.
- **Out (for now):**
  - Interactive web dashboard / hosted UI.
  - Pip/Docker packaging (can be added later if desired).
  - Commercial/proprietary backends not needed for the core showcase.
- **Future ideas:**
  - Web UI / interactive portfolio demo, vLLM / ExLlamaV2 / Ollama wrappers, SBC (Raspberry Pi / Jetson) hardware runs, pip/Docker release.

## 3. The team
Project prefix: `oo` (every role except the lead starts with `oo-`, also `"prefix"` in `.agents/roles.json`).

**Agreed model split** (pinned per role in `.agents/roles.json` for `kit-start`):
- `lead`: Gemini Neon (Medium)
- `oo-researcher`: Gemini Helium (High)
- `oo-builder`: Gemini Neon (High)
- `oo-checker`: Gemini Neon (High)

| Role | Does | May change (also in `.agents/roles.json`) |
|---|---|---|
| lead | plans, briefs, routes fixes, records, talks to user | AGENTS.md, .gitignore, .agents/*, agy-kit/*, inbox/*, outbox/*, working/* |
| oo-researcher | surveys offload methods, backend flags, hardware constraints, and primary sources | `working/research/*` |
| oo-builder | builds CLI, hardware profiler, backend adapters, optimizer, tests, benchmarks, charts, report & README drafts | `working/code/*`, `working/benchmarks/*`, `working/report/*` |
| oo-checker | reviews code, tests, real benchmarks, sources, charts, and README; reports findings, doesn't fix | nothing except its own result files |
| everyone | | `agy-kit/STATUS.md`, `agy-kit/QUESTIONS.md`, own `agy-kit/tasks/*.result.md` |

## 4. Folder layout
```text
OffloadOptimiser/
├── AGENTS.md, .agents/, .gitignore
├── inbox/              ← things coming in; the lead files them into working/
├── working/            ← everything in progress + reference material
│   ├── research/       ← offload technique taxonomy, backend flag refs, prior art
│   ├── code/           ← OffloadOptimiser CLI, profiler, backends, optimizer, tests
│   ├── benchmarks/     ← raw benchmark outputs, hardware profiles, reproducible scripts
│   └── report/         ← charts, technical benchmark report, portfolio README drafts
├── outbox/             ← the user's shelf: checked deliverables they will open themselves
└── agy-kit/            ← plan, workflow, records, bin/, templates/, tasks/
```

## 5. What "checked" means here
Before any deliverable earns `PASS` from `oo-checker` and enters `outbox/`:
- **Code & tests:** runs cleanly with zero errors and passes automated unit/integration tests.
- **Real, reproducible benchmarks:** every number is measured on actual hardware with exact command, hardware specs, and model/quant details recorded. Zero invented or extrapolated numbers; anything unmeasured is marked `[UNVERIFIED]`.
- **Verified sources:** every offload technique, flag, and hardware claim cites a primary source (official docs, repo, or paper) or is marked `[UNVERIFIED]`. Fact is separated from opinion; current info from outdated.
- **Portfolio polish:** clear, engaging `README.md`, clean readable charts (checked visually), and easy reproduction instructions. All IP is original.

## 6. Order of work
1. **Setup & guard smoke test** · done when: `PLAN.md`, `AGENTS.md`, `DECISIONS.md`, roles, and `roles.json` are written, hook self-test passes, setup is committed (with user OK), all 3 agents are running, and guard smoke test passes.
2. **Offload research (`oo-researcher` → `oo-checker`)** · done when: comprehensive taxonomy of `llama.cpp`, `PyTorch/HF`, and mobile/Apple Silicon offload methods + benchmark design passes review.
3. **Core CLI & optimizer (`oo-builder` → `oo-checker`)** · done when: hardware profiler, `llama.cpp` + `PyTorch/HF` offload adapters, auto-optimizer, and automated tests pass review.
4. **Real hardware benchmarks (`oo-builder` + user devices → `oo-checker`)** · done when: real reproducible runs on Linux PC (RTX 5070 12 GB), MacBook (8 GB), and iPhone 15 are logged and verified.
5. **Portfolio report, charts & README (`oo-builder` → `oo-checker` → `outbox/`)** · done when: charts, technical benchmark write-up, and GitHub `README.md` pass review and are copied to `outbox/`.

Workflow: see `agy-kit/WORKFLOW.md`.
