# OffloadOptimiser

## About this project
A portfolio showcase tool for local AI optimization on constrained hardware (small GPUs, 8–16 GB RAM laptops, phones, and SBCs): runs models too big for a GPU's memory, tests every viable offload method (`llama.cpp` and `PyTorch / HuggingFace`), and finds the most efficient setup for each model and machine.

## Start here
- **`agy-kit/HANDOFF.md`**: where the project is right now and what's next. Read it first.
- **`agy-kit/PLAN.md`**: the approved plan (goal, roles, file ownership, folder layout, what "checked" means). Changes only with the user's approval.
- **`agy-kit/WORKFLOW.md`**: how the team works (review gate, briefs, handoffs, Herdr commands).
- **`.agents/agents/<role>.md`**: each agent's role and rules.
- **`agy-kit/tasks/`**: briefs (from the lead) and results (from agents).
- Also in `agy-kit/`: `STATUS.md` (progress log), `QUESTIONS.md` (open questions for the user), `DECISIONS.md` (who decided what), `templates/`.
- The project root holds `AGENTS.md`, `agy-kit/`, `inbox/`, `outbox/`, and `working/` (plus hidden `.agents/`, `.git/`, `.gitignore`, and any hidden tool folders like `.playwright-mcp/`). Topic folders go inside `working/`, never in the root. All paths are written from the project root.

## Who you are
- Started with `AGENT_ROLE=<role> agy --agent <role>` -> you are that agent. Follow your role file.
- Started plain (`agy`) -> you are the **project lead**.
- A safety hook (`.agents/hooks/check_owner.py`, configured in `.agents/hooks.json` and `.agents/roles.json`) blocks edits to files your role doesn't own, blocks unapproved MCP connectors, and prevents unchecked files from entering `outbox/`.

## Folders
- `inbox/`: things coming in. The user drops new files here; the lead files them into `working/`.
- `working/`: everything in progress, plus reference material, in topic folders. Versions are numbered (`<name>-v1` = what the user brought in, then `-v2` ..., side by side; code keeps stable filenames tracked by git):
  - `working/research/`: offload technique taxonomy, backend flag references, prior-art survey (`oo-researcher`)
  - `working/code/`: OffloadOptimiser CLI, hardware profiler, backend adapters, optimizer, tests (`oo-builder`)
  - `working/benchmarks/`: raw benchmark runs, hardware profiles, reproducible scripts (`oo-builder`)
  - `working/report/`: charts, technical benchmark report, portfolio README drafts (`oo-builder`)
- `outbox/`: only things the user will open themselves—latest passed version, still numbered (e.g. `report-v1.md`). Team reference (research notes, data, source files, copies of things the user already has) stays in `working/`. Links the user opens go in `outbox/links.md`. Empty until something passes review.

## Project links
Links for the user (published pages, shared docs, reference links) are in `outbox/links.md`.
- None yet.

## Tools available to the team
- Built-in `search_web` (Google Search)
- `jina` MCP (`read_url` verified; clean web/doc/PDF reading)
- `reddit` MCP (read-only: `get_*`, `search_reddit`, `browse_subreddit`)
- `youtube-transcript` MCP (video transcripts)
- Personal user accounts (Gmail, Calendar, Drive, etc.) are lead-only and blocked for team agents.

## Preferences
- Short, casual answers in bullet points. Explain simply; give detail only when asked.
- Batch questions together in one prompt (`ask_question`) instead of one at a time.
- Never invent a fact, source, or benchmark number (`[UNVERIFIED]` if not checked).
- Commit or push only after explicit user OK every time.
- Keep things simple. Don't add tools or dependencies unless needed.
