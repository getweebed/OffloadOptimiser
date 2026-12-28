# Decisions

Every decision that shapes the project, newest last. **Decided by** is one of:
`user`, `lead`, `<agent>`, or `<agent> proposed, user approved`. Never record an agent's or the lead's idea as the user's decision.

| Date | Decision | Decided by |
|---|---|---|
| 2026-12-22 | Project goal: portfolio showcase tool ("OffloadOptimiser") for running local AI models too big for GPU memory, testing all viable offload methods, and finding the most efficient setup per model & machine. | user |
| 2026-12-22 | Deliverables: working CLI tool + auto-benchmarking & optimizer engine, plus technical write-up / benchmark report with charts for GitHub README. | user |
| 2026-12-22 | In-scope backends: `llama.cpp` (layer offload, MoE CPU offload, KV-cache quant, mmap/mlock, flash-attn) and `PyTorch / HuggingFace` (Accelerate CPU/disk offload, bitsandbytes, layer-streaming like AirLLM). | user |
| 2026-12-22 | Target benchmark hardware: real runs on Linux PC (Ryzen 7 7800X3D, RTX 5070 12 GB, 32 GB RAM), MacBook (8 GB RAM, M2 TBC), and iPhone 15. | user |
| 2026-12-22 | Team & prefix: prefix `oo-` with 3 roles (`oo-researcher`, `oo-builder`, `oo-checker`); model split: lead Neon (Medium), `oo-researcher` Helium (High), `oo-builder` Neon (High), `oo-checker` Carbon (Medium). | lead proposed, user approved |
| 2026-12-22 | Plan approved (`agy-kit/PLAN.md`), including `working/` layout (`research/`, `code/`, `benchmarks/`, `report/`), checker standards, and team tools (`search_web`, `jina`, read-only `reddit`, `youtube-transcript`). | lead proposed, user approved |
| 2026-12-23 | Pin per-role models in `.agents/roles.json` + `agy-kit/bin/kit-start` (`--model`), and change `oo-checker` from Gemini Carbon (Medium) to Gemini Neon (High). | lead proposed, user approved |
| 2026-12-23 | Phase 4 PC benchmark scope: Full PC suite (~60 GB: Qwen3-8B HF BF16 + GGUF, Qwen3-14B GGUF, Qwen3-32B GGUF, Qwen3-30B-A3B MoE GGUF); run immediately under realistic desktop VRAM load (~6.4 GiB free); finish Linux PC runs first before MacBook & iPhone 15. | user |
| 2026-12-28 | Redact MacBook Serial Number, Hardware UUID, Provisioning UDID, and local user path from `working/benchmarks/hardware-macbook-m2-8gb-{system.txt,json}`, filter them in `run-macbook-m2-8gb.sh`, rewrite git history from `bdeca27`, promote `outbox/README-v1.md` to root `README.md`, and commit & push Phase 5 before publishing. | oo-checker proposed, user approved |
