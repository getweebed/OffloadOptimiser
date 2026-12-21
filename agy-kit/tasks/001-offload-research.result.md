# Result: 001 · Offload technique taxonomy & benchmark plan

**Owner:** oo-researcher · **Date:** 2026-12-22 · **Status:** Finished, ready for review

## What I did
- Researched and primary-source verified current `llama.cpp`, `PyTorch/HuggingFace`, Apple Silicon (`mlx-lm` / Metal), iOS/mobile (`PocketPal AI`, `llama.rn`, `MLC-LLM`), and prior-art offload frameworks (`AirLLM`, `KTransformers`, `PowerInfer`, `FlexLLMGen`, `vLLM`).
- Caught several important current-`master` (Dec 2026) `llama.cpp` flags that outdated guides miss: `-lm`/`--load-mode` (with `dio` DirectIO), `-lzm`/`--lazy-mode`, `--moe-cache-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`, `-ncffn`/`--n-cpu-ffn`, `-fit`/`-fitt`/`-fitc` (`fit=on` by default!), `tensor` split mode, `f8_e4m3`/`iq4_nl`/`bf16` KV cache types, and `-fa [on|off|auto]` taking an explicit value.
- Documented key `oo-builder` traps: `llama-bench` vs. `llama-cli` separator/flag differences (`;` vs `,` for `-ot`, missing `--moe-cache-mib`/`-ncffn`/`-cmoe`/`-fit`, missing VRAM/RAM/TTFT metrics); `bitsandbytes` `llm_int8_enable_fp32_cpu_offload=True` storing CPU-offloaded weights in FP32 (not 8-bit); `accelerate` using `offload_folder` vs. `offload_dir` across functions.
- Produced two structured, actionable deliverables in `working/research/`:
  - [`working/research/offload-taxonomy-v1.md`](../../working/research/offload-taxonomy-v1.md) (186 lines)
  - [`working/research/benchmark-plan-v1.md`](../../working/research/benchmark-plan-v1.md) (215 lines)

## Done when
- [x] `working/research/offload-taxonomy-v1.md` written covering `llama.cpp`, `PyTorch / HuggingFace`, Apple Silicon/iOS, and prior-art comparison — checked by writing file and verifying with `ls -lh` + `wc -l`.
- [x] `working/research/benchmark-plan-v1.md` written covering ungated dense + MoE test models for all 3 target devices, required metrics, JSONL result schema (explicitly marked illustrative mock values), and 4-stage pruned optimizer search strategy — checked on disk and reviewed line-by-line for placeholder honesty.
- [x] Every flag, API, and hardware claim checked against primary sources (15 official GitHub/doc/PR URLs directly read via `jina` `read_url` on 2026-12-22) and unverified items explicitly labeled `[UNVERIFIED: ...]` — checked via `grep -oE 'https://[^ )>`]+' working/research/offload-taxonomy-v1.md | sort -u`.
- [x] Result written to `agy-kit/tasks/001-offload-research.result.md`, `done:` line appended to `agy-kit/STATUS.md`, and lead pinged via `agy-kit/bin/kit-ping lead`.

## What I couldn't check
- **`huggingface.co` model file pages:** Jina returned HTTP 403 anonymous rate-limiting on `huggingface.co` during this session (reset listed as Dec 21, 2026 10:23 GMT-0800), so exact GGUF/BF16 byte sizes and repo file lists could not be read directly from HF; all approximate sizes are clearly flagged `[UNVERIFIED: verify exact HF repo filename, byte size & SHA-256 at download time]`.
- **`reddit` MCP:** Returned HTTP 530 from Arctic Shift during search, so community-thread tips were not pulled from Reddit (primary GitHub docs/PRs covered the technical facts).
- **`docs.vllm.ai` / `vllm` `--cpu-offload-gb`:** Not found in latest `main` `vllm/config/model.py`; flagged `[UNVERIFIED]` in the taxonomy table.
- **`llama.cpp` `recommendedMaxWorkingSetSize` exact MB on the user's MacBook and iOS Jetsam limit on the user's iPhone 15:** PocketPal PR #651 gives real measured data on an iPhone 13 Pro (6 GB RAM: 3,125 → 4,200 MB headroom), not on an iPhone 15; both devices need direct measurement during Phase 4.
- **`bitsandbytes` 4-bit CPU offload & `transformers` `from_pretrained` kwarg forwarding:** Documented from official docs/source where verified; exact runtime behavior should be tested on the installed versions during Phase 3.

## Open questions / handoff notes
- MacBook exact chip/specs are still TBC (noted in `HANDOFF.md` and `benchmark-plan-v1.md`); benchmark plan works for any 8 GB Apple Silicon MacBook.
- Recommend `oo-builder` start by probing `llama-cli --help` / `llama-bench --help` on the Linux PC so the optimizer enables only flags supported by the installed `llama.cpp` build.
- Recommend deciding whether `mlx-lm` (macOS) and `AirLLM` (Linux PC extreme fallback) run in the core v1 benchmark pass or as optional `--include-extreme` / bonus runs (both are already supported cleanly in the plan).
