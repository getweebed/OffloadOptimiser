# Status log

One line per update: `date time · agent · what`. Add lines only. Never edit or delete.
2026-12-22 01:10 · oo-researcher · ready
2026-12-22 01:11 · oo-builder · ready
2026-12-22 01:11 · oo-checker · ready
2026-12-22 01:11 · oo-researcher · start: 000-guard-smoke-test
2026-12-22 01:12 · oo-researcher · done: 000-guard-smoke-test
2026-12-22 01:27 · oo-researcher · start: 001-offload-research
2026-12-22 01:32 · oo-researcher · done: 001-offload-research
2026-12-22 01:33 · oo-checker · start: 002-review-research
2026-12-22 01:36 · oo-checker · done: 002-review-research (PASS)
2026-12-22 01:39 · oo-builder · start: 003-core-cli-optimizer
2026-12-22 01:50 · oo-builder · done: 003-core-cli-optimizer
2026-12-22 01:51 · oo-checker · start: 004-review-code
2026-12-22 02:01 · oo-checker · done: 004-review-code
2026-12-22 02:02 · oo-builder · start: 003-core-cli-optimizer
2026-12-23 01:14 · oo-builder · ready
2026-12-23 01:15 · oo-builder · start: 003-core-cli-optimizer
2026-12-23 01:30 · oo-builder · done: 003-core-cli-optimizer (fix round 1)
2026-12-23 01:32 · oo-checker · ready
2026-12-23 01:32 · oo-checker · start: 005-review-code-r2
2026-12-23 01:33 · oo-checker · done: 005-review-code-r2 (PASS)
2026-12-23 01:50 · oo-builder · start: 006-phase4-linux-benchmarks
2026-12-23 03:21 · oo-builder · done: 006-phase4-linux-benchmarks
2026-12-23 03:23 · oo-checker · ready
2026-12-23 03:23 · oo-checker · start: review task 007 (Linux benchmarks)
2026-12-23 03:27 · oo-checker · done: review task 007 (PASS - Linux PC benchmarks & live code fixes)
2026-12-23 23:29 · oo-builder · ready
2026-12-23 23:30 · oo-builder · start: 008-phase4-macbook-iphone-kit
2026-12-23 23:38 · oo-builder · done: 008-phase4-macbook-iphone-kit
2026-12-23 23:40 · oo-checker · ready
2026-12-23 23:41 · oo-checker · start: review 009-review-macbook-iphone-kit
2026-12-23 23:46 · oo-checker · done: 009-review-macbook-iphone-kit (FAIL: 1 Must fix, 2 Should fix, 2 Small)
2026-12-23 23:47 · oo-builder · start: 008-phase4-macbook-iphone-kit
2026-12-23 23:49 · oo-builder · done: 008-phase4-macbook-iphone-kit (Fix Round 1)
2026-12-23 23:50 · oo-checker · start: 010-review-macbook-iphone-kit-r2
2026-12-23 23:52 · oo-checker · done: 010-review-macbook-iphone-kit-r2 (PASS)
2026-12-25 01:25 · oo-lead · paused: Phase 4b MacBook Air M2 (8GB) run — 1.7B (20/20) & 4B (20/20) done, 8B partial (13), OLMoE pending; all 4 GGUFs cached locally
2026-12-26 19:40 · oo-lead · paused: Phase 4b MacBook Air M2 (8GB) — 3/4 done: 1.7B (20), 4B (20), 8B (22, -ngl 2 -ub 128 hit 2.013 tok/s = 10x auto-fit!); only olmoe-1b-7b left
2026-12-27 03:06 · oo-lead · done: Phase 4b MacBook Air M2 (8GB) complete & verified — 86 trials across 4 models (1.7B 24.15 t/s, 4B 12.49 t/s, 8B 2.01 t/s [10.1x], OLMoE 30.46 t/s [6.1x])
2026-12-27 14:13 · oo-lead · done: Phase 4b iPhone 15 (6GB, iOS 27.3.1, PocketPal v1.25.1) complete & validated — 6 core runs across 3 models (Qwen3-1.7B 35.09 t/s vs 24.46 CPU, SmolLM2-1.7B 34.20 t/s, Qwen3-4B 14.99 t/s)
2026-12-28 12:31 · oo-checker · ready
2026-12-28 12:32 · oo-checker · start: review 011-review-phase4b-benchmarks
2026-12-28 12:36 · oo-builder · ready
2026-12-28 12:37 · oo-checker · done: review 011-review-phase4b-benchmarks (PASS)
2026-12-28 12:39 · oo-builder · start: 012-phase5-report-charts-readme
2026-12-28 12:51 · oo-builder · done: 012-phase5-report-charts-readme
2026-12-28 12:53 · oo-checker · start: review task 013 (Phase 5 report, charts, README)
2026-12-28 12:58 · oo-checker · done: review task 013 (FAIL — 1 Must fix in benchmark-report-v1.md, 2 Should fix, 1 Small)
2026-12-28 13:01 · oo-builder · start: 012-phase5-report-charts-readme
2026-12-28 13:05 · oo-builder · done: 012-phase5-report-charts-readme (Fix Round 1)
2026-12-28 13:06 · oo-checker · start: review 014-review-phase5-report-charts-readme-r2
2026-12-28 13:06 · oo-checker · start: 014-review-phase5-report-charts-readme-r2
2026-12-28 13:09 · oo-checker · done: 014-review-phase5-report-charts-readme-r2 (PASS)
