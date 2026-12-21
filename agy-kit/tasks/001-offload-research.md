# 001 · Offload technique taxonomy & benchmark plan

**Owner:** oo-researcher
**From:** lead · **Date:** 2026-12-22 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Produce the primary-sourced research foundation for **OffloadOptimiser** so `oo-builder` can design and implement the CLI, backend adapters, auto-optimizer, and real hardware benchmark suite.

User's verbatim project idea:
> "This idea is for showcase in my portfolio. The idea's focus is local AI optimisation for hardware that is usually incapable of handling said local model: small GPUs, 8 to 16 GB RAM laptops, phones and single-board computers. It is a tool that runs models too big for a GPU’s memory, tries every known way to offload them, and finds the most efficient setup for each model and machine."

User's verbatim target hardware:
> "PC:
> - Ryzen 7 7800X3D
> - RTX 5070 12GB
> - 16x2GB RAM
>
> Macbook:
> 8GB of RAM, M2 chip (?) will confirm soon
>
> Phone: iPhone 15"

## Inputs
- `agy-kit/PLAN.md` (approved scope, backends, hardware, checker standards)
- `AGENTS.md` (ground rules & available tools)
- Tools available: `search_web` (primary), `jina` (`read_url` for official docs/repos/papers), `reddit` (read-only community tips), `youtube-transcript` (if needed).

## Rules / limits
- Only create/edit files inside `working/research/` (plus `agy-kit/STATUS.md`, `agy-kit/QUESTIONS.md`, and `agy-kit/tasks/001-offload-research.result.md`).
- **Zero invented facts, flags, or numbers.** Every CLI flag, library API, and hardware constraint must cite a primary source (official docs, GitHub repo/commit/PR, or paper) with URL and date/status. Mark anything not directly verified as `[UNVERIFIED]`; unopened/paywalled sources as `[UNVERIFIED: not opened]`.
- Separate fact from opinion, and current flags/APIs from deprecated/outdated ones.
- Keep both documents structured, concise, and immediately actionable for `oo-builder`.

## Done when
- [ ] `working/research/offload-taxonomy-v1.md` written covering:
  - **`llama.cpp` offload methods:** exact verified CLI flags & behavior for partial GPU layer offload (`-ngl`), MoE expert CPU offload (`-ot`/`--override-tensor`, `--cpu-moe`/`--n-cpu-moe` or current equivalents), KV-cache quantization (`-ctk`/`-ctv`), flash attention (`-fa`), `mmap`/`--no-mmap`/`--mlock`, split modes, batch/ubatch & thread tuning, plus Metal (8 GB Apple Silicon) and iOS/mobile (`llama.cpp` / PocketPal / MLC-LLM) notes.
  - **`PyTorch / HuggingFace` offload methods:** verified APIs for `accelerate` (`device_map`, `max_memory`, GPU+CPU+disk offload, `offload_folder`, `offload_state_dict`), `bitsandbytes` (4-bit/8-bit + CPU offload), AirLLM-style layer-by-layer streaming, and any other notable verified offload methods/libraries.
  - **Prior art & portfolio angle:** concise comparison of existing tools (`llama-bench`, `AirLLM`, `ktransformers`, etc.) and how OffloadOptimiser differentiates itself.
- [ ] `working/research/benchmark-plan-v1.md` written covering:
  - Concrete, freely downloadable open-weight test models (both dense and MoE) tailored to intentionally stress each of the 3 target devices: Linux PC (RTX 5070 12 GB + 32 GB RAM), MacBook (8 GB unified RAM), and iPhone 15 (6 GB RAM / iOS Jetsam limits).
  - Exact metrics to capture (prefill tok/s, decode tok/s, TTFT, peak VRAM, peak system RAM/RSS, OOM/stability status, exact CLI/config) and a recommended JSON result schema for `oo-builder`.
  - Search-space & pruning strategy for the auto-optimizer (how to find the best offload config efficiently without brute-forcing hundreds of OOM runs).
- [ ] Every flag, API, and hardware claim checked against its primary source (URLs verified) and clearly labeled if `[UNVERIFIED]`.
- [ ] Result written to `agy-kit/tasks/001-offload-research.result.md`, `done:` line added to `agy-kit/STATUS.md`, and lead pinged.
