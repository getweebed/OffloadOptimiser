# 009 · Review: MacBook Air M2 (8 GB) Run Kit, iPhone 15 Checklist & macOS Code Audit

**Owner:** oo-checker
**From:** lead · **Date:** 2026-12-23 · **Report to:** lead (`agy-kit/bin/kit-ping lead`)

## Goal
Review `oo-builder`'s Phase 4b deliverables (`008-phase4-macbook-iphone-kit`): the 6 macOS/Apple Silicon + mobile-import code fixes in `working/code/`, `working/benchmarks/run-macbook-m2-8gb.sh`, `working/benchmarks/macbook-m2-8gb-guide.md`, `working/benchmarks/iphone15-pocketpal-checklist.md`, and `working/benchmarks/iphone15-results-template.json`. Verify everything is rock-solid before the user pulls onto their **MacBook Air, M2, 8 GB, macOS 27.3 (Golden Gate)** and runs PocketPal AI on their **iPhone 15 (6 GB, A16 Bionic)**.

## Inputs
- `agy-kit/tasks/008-phase4-macbook-iphone-kit.md` (brief)
- `agy-kit/tasks/008-phase4-macbook-iphone-kit.result.md` (maker's result)
- `agy-kit/PLAN.md` (Section 5: What "checked" means)
- `working/research/benchmark-plan-v1.md` & `working/research/offload-taxonomy-v1.md`
- Changed code in `working/code/` (`git diff working/code/`)
- New files in `working/benchmarks/`:
  - `working/benchmarks/run-macbook-m2-8gb.sh`
  - `working/benchmarks/macbook-m2-8gb-guide.md`
  - `working/benchmarks/iphone15-pocketpal-checklist.md`
  - `working/benchmarks/iphone15-results-template.json`

## Rules / limits
- You are a checker: report findings ranked **Must fix / Should fix / Small**, naming file, location, and owner (`oo-builder`). Do NOT edit any project files except `agy-kit/STATUS.md`, `agy-kit/QUESTIONS.md`, and your own `agy-kit/tasks/009-review-macbook-iphone-kit.result.md`.
- Check the real thing: run the unit test suite (`working/benchmarks/.venv/bin/python -m unittest discover -s working/code/tests -t working/code -v` and zero-dep `PYTHONPATH=working/code/src python3 -m unittest ...`), run `bash -n`, `--help`, and `--dry-run` on `run-macbook-m2-8gb.sh`, validate `iphone15-results-template.json` with `python3 -m json.tool`, and test `offload-opt import-mobile` (rejection on unfilled template + strict schema v1.0 pass on a temporary filled copy in `/tmp`).
- Check macOS Bash 3.2 & BSD userland pitfalls in `run-macbook-m2-8gb.sh` (e.g., no Bash 4+ `declare -A`, `${var,,}`, `mapfile`, GNU-only `sed -i`, `stat -c`, `sha256sum`, `readlink -f` issues on macOS).
- Check honesty: zero invented numbers, sizes, commit SHAs, or benchmark claims. Verify exact consistency between guides, script flags, `.gitignore`, and CLI options.

## Done when
- [ ] Unit tests re-run independently in both venv and system Python (report exact pass/fail counts).
- [ ] `working/code/` diff reviewed for macOS / Apple Silicon Metal correctness and regressions.
- [ ] `working/benchmarks/run-macbook-m2-8gb.sh` checked for macOS Bash 3.2 / BSD compatibility, `--help`, `--dry-run`, `--models` validation, and safe error handling.
- [ ] `working/benchmarks/macbook-m2-8gb-guide.md` and `working/benchmarks/iphone15-pocketpal-checklist.md` checked for accuracy, clarity, and exact CLI/flag consistency.
- [ ] `working/benchmarks/iphone15-results-template.json` + `offload-opt import-mobile --replace` verified (unfilled rejection + filled strict schema v1.0 import + `offload-opt analyze`).
- [ ] Clear `**Verdict:** PASS` or `**Verdict:** FAIL` written to `agy-kit/tasks/009-review-macbook-iphone-kit.result.md`, `done:` logged in `agy-kit/STATUS.md`, and lead pinged.
