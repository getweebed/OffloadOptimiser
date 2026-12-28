# Questions for the user

Anyone adds a question here when the user needs to decide something. The user answers under it (or tells the lead, who writes it in). Once answered, the lead records the decision in `agy-kit/DECISIONS.md` and marks the question **answered**.

Format:
```markdown
## Q<number> · YYYY-MM-DD · asked by <role> · OPEN
Question, with options if there are any.
**Answer:**
```

## Q1 · 2026-12-28 · asked by oo-checker (routed by lead) · answered
Before flipping `getweebed/OffloadOptimiser` from private to public, `working/benchmarks/hardware-macbook-m2-8gb-system.txt` (lines 24–26, committed in `bdeca27`) contained your MacBook Air M2's real `Serial Number (system)`, `Hardware UUID`, and `Provisioning UDID` (and `hardware-macbook-m2-8gb.json` line 86 had a local macOS home path). How would you like to handle this?
- Option A (Recommended): Redact those lines in `hardware-macbook-m2-8gb-system.txt` + filter them in `run-macbook-m2-8gb.sh`, AND rewrite git history from `bdeca27` before making the repo public so they don't remain in public commit history.
- Option B: Redact in a new commit only (no history rewrite).
- Option C: Leave as-is.
**Answer:** Option A — redact the MacBook info, rewrite history from `bdeca27`, and commit and push before publishing (user approved 2026-12-28).
