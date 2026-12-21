# Starter kit

`newproject-agy <name>` copies this starter kit into a new project folder next to `herdr-agy-kit`. By hand: `cp -R <kit folder>/starter-kit/. <new project folder>/` (the `/.` also copies the hidden `.agents/` folder). Then follow `GUIDE.md` in the kit folder. The lead fills in placeholders during planning and can delete this README.

| File | What it is |
|---|---|
| `AGENTS.md` | Read by every session at start. The lead fills in about, folders, and tools |
| `.agents/hooks.json` | Turns on the `PreToolUse` safety guard hook |
| `.agents/roles.json` | Who may change which files, project prefix, checkers, allowed MCP tools |
| `.agents/hooks/check_owner.py` | The safety guard (ownership, connectors, outbox review gate) |
| `.agents/hooks/test_check_owner.sh` | Self-test: `bash .agents/hooks/test_check_owner.sh` |
| `.agents/agents/` | Role files go here (`<role>.md`); started via `agy-kit/bin/kit-start <role>` |
| `inbox/` | Things coming in from you; the lead files them into `working/` |
| `working/` | Everything in progress + reference material, in topic folders |
| `outbox/` | Your shelf: only checked deliverables you will open yourself (`links.md` for URLs) |
| `agy-kit/WORKFLOW.md` | The team playbook: review gate, briefs, handoffs, Herdr commands |
| `agy-kit/PLAN.md` | Approved project plan (goal, roles, folders, what "checked" means) |
| `agy-kit/HANDOFF.md` | Where things stand, for the next lead session |
| `agy-kit/STATUS.md`, `QUESTIONS.md`, `DECISIONS.md` | Progress log, open user questions, who decided what |
| `agy-kit/bin/` | Herdr helper scripts (`kit-start`, `kit-task`, `kit-wait`, `kit-hash`, `kit-ping`) |
| `agy-kit/templates/` | Role (maker / checker), brief, result, and page-rules templates |
| `agy-kit/extras/` | Optional add-ons (e.g. `check_js.py`). Delete if not needed |
| `agy-kit/tasks/` | Briefs and results |
