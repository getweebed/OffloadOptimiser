# WORKFLOW.md: how this Antigravity agent team works

The same rules for every project, coding or not. Project-specific details (roles, folders, what "checked" means) live in `agy-kit/PLAN.md` and `AGENTS.md`. This file is the playbook. Lessons from earlier projects are noted in brackets so you can see why a rule exists.

## 1. The people
- **The user is the creative director.** They judge taste, direction, and priorities, and make every real decision. They should never have to catch silly mistakes.
- **The lead** (the `agy` session started without `--agent`) plans, writes task briefs, hands out work, routes fixes, keeps the records, and talks to the user. It is the hub. **The lead is the project manager and makes no content itself:** no drafts, summaries, explainers, analyses, or fixes to the work. Content comes from makers and goes through a checker. If no role fits a request, the lead proposes a role instead of doing the work.
- **Makers** produce the work (writing, research, design, code...), each in their own files.
- **Checkers** review makers' work. They find problems and don't fix them.
- Agents are separate Antigravity CLI (`agy`) sessions, each in its own Herdr terminal, so the user can watch any of them and talk to them directly. They are started by `agy-kit/bin/kit-start <role>`, which launches `AGENT_ROLE=<role> agy --agent <role>`. Team roles never run as hidden subagents (`mainAgent: true`, `subagent: false`).

## 2. Plan before building
- Every project starts with a conversation, not files. The lead agrees the plan with the user one question or decision at a time (section 5), then waits for go-ahead before building.
- `agy-kit/PLAN.md` holds the approved plan: goal, scope, roles and file ownership, folder layout, what "done" and "checked" mean, and order of work. It changes only with the user's approval.
- **Plan the full scope.** Cover everything the user asked for. If it looks too big, say so and still plan all of it. Cutting scope is the user's decision, never the lead's. [Plans got quietly trimmed to look achievable.]
- Start small. One lead + one maker + one checker is a team. Add roles when work piles up.
- **Direction round:** where taste matters, makers produce 2–3 small, clearly different options. Once checked, they go to `outbox/` for the user to choose from.
- **Role names** must match in three places: `.agents/roles.json`, `.agents/agents/<role>.md`, and its `name:` line. Lowercase-with-dashes, max 32 characters, starting with the project **prefix** (2–4 lowercase letters + dash, e.g. `ca-researcher`), because Herdr tab names are global across projects. The lead stays plain `lead` in `roles.json` (and `<prefix>-lead` if naming its Herdr tab).
- **Setup comes first.** No content work starts until the Setup checklist in `agy-kit/HANDOFF.md` is ticked: plan written, roles created, agents running, guard smoke test passed. [A lead wrote content before setup was done.]

## 3. Files, not chat
```text
inbox/                                    things coming in; the lead files them into working/ (not in git)
working/                                  everything in progress + reference material, in topic folders
outbox/                                   the user's shelf: checked deliverables they will open themselves
outbox/links.md                           links the user will open (only the lead edits it)
agy-kit/                                  team records, scripts, and playbook
agy-kit/tasks/NNN-short-name.md           brief, written by the lead
agy-kit/tasks/NNN-short-name.result.md    result, written by the agent who did it
agy-kit/STATUS.md                         progress log, one line per start/finish (add only)
agy-kit/QUESTIONS.md                      open questions for the user
agy-kit/DECISIONS.md                      dated decisions + who made them
agy-kit/HANDOFF.md                        where things stand, for the next lead session
```
- **Project root stays clean:** `AGENTS.md`, `agy-kit/`, `inbox/`, `outbox/`, `working/` (plus hidden `.agents/`, `.git/`, `.gitignore`, and tool hidden folders). Topic folders live inside `working/`. All paths are written from the project root.
- **Every task gets a brief**, even a five-minute check. A brief has **Goal, Owner, Rules / limits, Done when** (checklist), and **Report to**. Templates are in `agy-kit/templates/`. The brief needs exact `**Owner:** <role>` so the hook allows that role to write `.result.md`. **Fixes after a failed check stay in the quick lane:** the lead appends the fix list to the same brief, and the maker fixes the same version and adds to the same result file.
- Hand over tasks with `agy-kit/bin/kit-task <role> NNN-...`, which clears the agent's chat (`/clear`) and sends `"new task: read agy-kit/tasks/NNN-....md"`. Everything the agent needs is in the brief, its role file, and `PLAN.md`.
- **Decisions record who made them:** `user`, `lead`, `<agent>`, or `<agent> proposed, user approved`. Never record your own idea as the user's decision.
- **Numbered versions, side by side.** Anything the user reviews/receives is numbered: `<name>-v1` (what the user brought in, kept frozen in `working/`), then `-v2`, `-v3` beside it—never overwriting an older version so the user and checker can always compare. Multi-file versions get their own folder (`working/paper/v2/`) while filenames still end with `-v2` (`paper-v2.tex`, not `v2.tex`). For each new version, the lead moves the maker's ownership in `.agents/roles.json` to the new version so earlier versions stay frozen, then validates JSON with `python3 -m json.tool .agents/roles.json`. Code is the exception (filenames must stay stable; git tracks every version).
- **Inbox / working / outbox:** If the user gives a file path outside the project (e.g. `~/Downloads`), the lead copies it into `inbox/` (`cp -p`) and files it into `working/`. **`outbox/` only holds checked deliverables the user will open themselves**, copied only after a checker's `PASS` (with fingerprint). Team reference (research notes, data, source files, copies of things the user already has) stays in `working/`. Remove obsolete options from `outbox/` once decided; their `working/` copy stays.
- **Published pages & `outbox/links.md`:** Published pages stay in `working/` and their link goes into `outbox/links.md` only after a checker PASS (naming the passing task and `working/` source file). Republish new passed versions to the same link.

## 4. The review gate (the most important rule)
1. Every draft passes a checker before the user sees it. The user judges taste only.
2. The checker starts only after the maker finishes and writes its result file.
3. The checker reports and never fixes. Findings are ranked **Must fix / Should fix / Small**, naming file, location, and owner. **A PASS means zero Must fix left.**
4. The lead routes fixes back to the maker until it passes. If a fix fails twice, find the root cause before trying a third time. **After three fix rounds without a PASS, stop and escalate to the user.**
5. While a checker reviews, nobody edits anything the reviewed work depends on. [Mid-review edits force a full re-check.]
6. Checkers test the worst realistic case (1x normal display, phone width, strict reader, primary source).
7. Check the real thing: open the page, read the PDF, run the code, follow every link. State clearly anything that could *not* be checked.
8. **A later FAIL removes only that version from `outbox/` immediately** (its `working/` copy stays; older passed versions stay in `outbox/`). If a published page fails re-check, remove its line from `outbox/links.md` until republished with a new PASS.

## 5. The lead's habits
- **One thing at a time with the user:** state what finished, propose the single next step or question, and wait. (Routine yes/no approvals for the current step may be grouped in a short list.)
- **Start from what's on file:** if user files or checked research already contain the material, have a maker draft from it for the user to edit instead of interviewing them one question at a time.
- **Push back on priorities:** if a request skips unfinished setup, the review gate, or the plan's order of work, name the conflict in one line and recommend the right order. The user decides.
- **Pre-flight check before every dispatch:**
  - **Files:** everything needed is inside the project (copy into `inbox/` or start agent with `--add-dir`).
  - **Tools & permissions:** verify the agent has the needed tools in `.agents/roles.json` and test connectors with a harmless read-only call before relying on them.
  - **Files under review:** never assign edits to a file currently being reviewed by a checker.
  - **New scripts:** test once before relying on them.
- **Quote the user's answers verbatim** inside briefs (summaries beside quotes, never replacing them) and double-check every brief against `PLAN.md`.
- **Keep the user posted unprompted:** done, blocked, stuck, or needs a decision.
- **Stuck agents:** if `kit-wait` reports `blocked`, read the tab with `hc read <role>` and explain the permission prompt to the user. If quota/rate-limited, tell the user when it resets rather than restarting agents in a loop.
- **Tools belong to the user:** agents never touch the user's personal apps, browser window, accounts, or OS settings.
- **The lead is the hub:** agents don't message each other. If the user talks to an agent directly, that agent notifies the lead.
- **Write lessons down straight away** (in the right role file or `WORKFLOW.md` with the incident in brackets). When the user catches something a checker passed, add the lesson to that checker's role file the same day. Report general workflow hiccups to `projects-manager`.

## 6. Rules enforced by the safety hook (`.agents/hooks/check_owner.py`)
- Runs on `PreToolUse` (configured in `.agents/hooks.json`) before file edits/writes, shell commands (`run_command`), MCP calls (`call_mcp_tool` / `mcp_*`), and subagent/workflow/swarm tools.
- Ownership rules live in `.agents/roles.json`. No `AGENT_ROLE` means `lead`.
- **Connectors:** agents may use only MCP patterns listed in `"agent_tools"` (empty by default). Personal accounts are blocked for agents.
- **No subagents for team roles:** role files disable subagent tools and `check_owner.py` blocks `invoke_subagent`, `define_subagent`, `run_workflow`, and `swarm` for non-lead roles.
- **Fail-closed for agents on broken config:** if `.agents/roles.json` has a typo, agents are denied via valid JSON (`{"decision": "deny"}`) while the lead gets a warning so it can fix `roles.json`.
- Everyone may append to `agy-kit/STATUS.md` and `agy-kit/QUESTIONS.md`, write their own `.result.md`, run `agy-kit/bin/kit-hash`, and run `agy-kit/bin/kit-ping lead`.
- **`outbox/` gate (for everyone, including lead):** requires a listed checker's latest `**Verdict:** PASS`, matching `**Reviewed:**` path, matching SHA-256 `**Fingerprint:**`, version suffix (`-vN`), and copy-only (`cp`/`mv`). Only `outbox/links.md` and `outbox/README.txt` may be edited directly by the lead. Removing from `outbox/` is always allowed.
- Only the lead runs mutating git commands or `kit-start`/`kit-task`/`kit-wait`.
- Shell checks are best-effort (tools writing through custom flags like `pandoc -o` aren't parsed), so before every commit the lead runs `git status` and verifies every changed file belongs to its owner.
- **Never work around a block.** If a rule gets in the way of legitimate work, notify the lead.

## 7. Sessions and restarts
- **Agents start every task fresh:** `kit-task` sends `/clear` before each new brief.
- **The lead keeps `agy-kit/HANDOFF.md` current** after every step (including its Herdr tab name, background servers, and next step).
- **Before clearing or restarting the lead**, stop its background tasks (e.g. local HTTP servers).
- **Suggest a fresh start after each finalized draft:** `"Draft vN is done and HANDOFF.md is up to date. Good moment to /clear (or restart if tools/settings changed)."` Never clear or restart on your own.
- **Closing a Herdr tab ends that agent**, while files stay safe. Restart with `kit-start <role>` and tell it to resume from its saved files. Closing the Herdr window does *not* end tabs—Herdr Core keeps them alive until closed or rebooted.

## 8. The lead's scripts and Herdr commands
Scripts in `agy-kit/bin/` handle all Herdr coordination safely (only the lead runs `kit-start`, `kit-task`, `kit-wait`):

| Action | Command |
|---|---|
| Start an agent | `agy-kit/bin/kit-start <role>` (validates role name/prefix, starts `agy --agent <role>`, waits for `ready`) |
| Dispatch a task | `agy-kit/bin/kit-task <role> <NNN-name>` (validates brief, `/clear`s agent, sends brief, confirms `start:`) |
| Wait for completion | `agy-kit/bin/kit-wait <role> <NNN-name>` (run in background; exits with `done`, `blocked`, `gone`, `stalled`, or `timeout`) |
| Fingerprint a file | `agy-kit/bin/kit-hash <file>` (identical SHA-256 format on Linux and macOS) |
| Ping lead / manager | `agy-kit/bin/kit-ping <lead\|projects-manager> "<msg>"` (agents may only ping `lead`) |
| Inspect agent screen | `hc read <role>` |
| List Herdr tabs | `hc ls` |
| Stop an agent | `hc kill <role>` |

- **The result file is the truth.** When `kit-wait` exits, read the `.result.md` file and verify on disk before acting. The lead stays quiet while waiting.

## 9. Options for bigger projects (not the default)
- **Checker -> maker directly** (only with user's OK): same 3-round escalation limit, lead still handles taste/plan/invariants and presents to user.
- **Specialized checkers** (one per deliverable type) once a project grows.
