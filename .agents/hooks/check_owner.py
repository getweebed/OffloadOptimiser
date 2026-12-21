#!/usr/bin/env python3
"""File-ownership, connector, and review-gate guard for Antigravity CLI (`agy`).

Antigravity runs this PreToolUse hook before file writes/edits, shell commands,
MCP calls, and subagent/workflow tools (configured in `.agents/hooks.json`).

Protocol (Antigravity strict protojson):
  - Input on stdin: camelCase JSON (`toolCall: {name, args}`, `cwd`, `workspacePaths`, ...)
  - Output on stdout (ALWAYS exit 0):
      {}                                       -> allow
      {"decision": "allow", "reason": "..."}   -> allow with notice
      {"decision": "deny",  "reason": "..."}   -> hard block
  Because workspace PreToolUse hooks in Antigravity fail open on non-zero exits
  or invalid JSON, every error is caught: agents are explicitly denied via valid
  JSON (fail-closed), while the lead gets a stderr warning so it can repair
  `.agents/roles.json`.

Who is asking:
  - An agent started by `kit-start` with `AGENT_ROLE=<role>` -> that role
  - Neither `AGENT_ROLE` nor agent identity -> `lead`
  - Any helper subagent (`isSubagent` / `parentConversationId` / `agentId`) ->
    cannot write project files or call disallowed connectors.
"""
import fnmatch
import hashlib
import json
import os
import re
import shlex
import sys

TASKS = "agy-kit/tasks"
DEFAULT_AGENT_TOOLS = []

FILE_TOOLS = {
    "write_file",
    "edit_file",
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
}
SUBAGENT_TOOLS = {
    "invoke_subagent",
    "define_subagent",
    "manage_subagents",
    "run_workflow",
    "swarm",
}

# Git subcommands that mutate files, history, or configuration (lead only).
GIT_WRITES = {
    "add", "commit", "checkout", "switch", "restore", "reset", "rm", "mv",
    "stash", "clean", "merge", "rebase", "revert", "push", "pull",
    "cherry-pick", "apply", "am", "branch", "tag", "worktree", "config",
    "update-ref", "update-index", "symbolic-ref", "notes", "replace",
    "filter-branch", "filter-repo", "init", "submodule", "sparse-checkout",
    "read-tree", "checkout-index", "bisect", "gc", "prune",
}
GIT_LISTING = {
    "stash": ("list", "show"),
    "worktree": ("list",),
    "notes": ("list", "show"),
    "submodule": ("status", "summary"),
    "sparse-checkout": ("list",),
}
BRANCH_WRITES = {
    "-d", "-D", "--delete", "-m", "-M", "--move", "-c", "-C", "--copy",
    "-f", "--force", "-u", "--set-upstream-to", "--unset-upstream",
    "--edit-description", "-t", "--track",
}
BRANCH_READS = {
    "-l", "--list", "-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose",
    "--show-current", "--contains", "--no-contains", "--merged", "--no-merged",
    "--points-at", "--sort", "--format", "--column", "--no-column", "-i", "--ignore-case",
}
TAG_WRITES = {
    "-d", "--delete", "-a", "--annotate", "-s", "--sign", "-u", "--local-user",
    "-m", "--message", "-F", "--file", "-f", "--force", "-e", "--edit",
}
TAG_READS = {
    "-l", "--list", "-n", "--contains", "--no-contains", "--merged", "--no-merged",
    "--points-at", "--sort", "--format", "--column", "--no-column", "-i", "--ignore-case",
}
PREFIXES = {
    "sudo", "command", "env", "xargs", "then", "do", "else", "elif", "if",
    "while", "until", "!", "time", "nohup", "nice", "timeout", "exec", "builtin",
}
OPTION_VALUES = {
    "truncate": ("-s", "-r"),
    "touch": ("-t", "-d", "-r"),
    "cp": ("-t",),
    "mv": ("-t",),
    "ln": ("-t",),
    "install": ("-t", "-m", "-o", "-g"),
}
UNKNOWN = "?"


def emit_allow(reason=None):
    if reason:
        print(json.dumps({"decision": "allow", "reason": reason}))
    else:
        print("{}")
    sys.exit(0)


def block(msg):
    print(json.dumps({"decision": "deny", "reason": msg}))
    sys.exit(0)


def resolve_project(data):
    env_dir = os.environ.get("AGY_PROJECT_DIR")
    if env_dir:
        return os.path.realpath(env_dir)
    ws = data.get("workspacePaths") or []
    cwd = data.get("cwd") or ""
    if isinstance(ws, list) and ws:
        for p in ws:
            rp = os.path.realpath(p)
            if os.path.isfile(os.path.join(rp, ".agents", "roles.json")):
                return rp
        return os.path.realpath(ws[0])
    if cwd and os.path.isfile(os.path.join(os.path.realpath(cwd), ".agents", "roles.json")):
        return os.path.realpath(cwd)
    return os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def load_config(project):
    cfg_path = os.path.join(project, ".agents", "roles.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    everyone = cfg.get("everyone", [])
    roles = cfg["roles"]
    tools = cfg.get("agent_tools", DEFAULT_AGENT_TOOLS)
    checkers = cfg.get("checkers")
    lists = [("everyone", everyone), ("agent_tools", tools)] + list(roles.items())
    for name, pats in lists + ([("checkers", checkers)] if checkers is not None else []):
        if not isinstance(pats, list):
            raise ValueError(f"'{name}' in .agents/roles.json must be a list like [\"a/*\"]")
    return everyone, roles, tools, checkers


def expand(text, shell_vars):
    def sub(m):
        name = m.group(1) or m.group(2)
        return shell_vars.get(name, os.environ.get(name, m.group(0)))
    return re.sub(r"\$\{(\w+)\}|\$(\w+)", sub, text)


def rel(path, cwd, project):
    if "$" in path or "`" in path or "$" in cwd or "`" in cwd:
        return UNKNOWN
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        path = os.path.join(cwd, path)
    path = os.path.realpath(path)
    if os.path.normcase(path) == os.path.normcase(project):
        return "."
    if not os.path.normcase(path).startswith(os.path.normcase(project + os.sep)):
        return None
    return os.path.relpath(path, project).replace(os.sep, "/")


def result_owner(r, project):
    m = re.fullmatch(re.escape(TASKS) + r"/(.+)\.result\.md", r)
    if not m:
        return None
    try:
        with open(os.path.join(project, TASKS, m.group(1) + ".md"), encoding="utf-8") as f:
            hit = re.search(r"\*\*Owner:\*\*\s*([A-Za-z0-9_-]+)", f.read())
            return hit.group(1) if hit else None
    except OSError:
        return None


def allowed(role, r, everyone, roles, project):
    if r is None:
        return True
    pats = roles[role] + everyone
    if any(fnmatch.fnmatch(r, p) for p in pats):
        return True
    if os.path.isdir(os.path.join(project, r)) and any(fnmatch.fnmatch(r + "/", p) for p in pats):
        return True
    return result_owner(r, project) == role


def owner_of(r, roles, project):
    owners = [role for role, pats in roles.items() if any(fnmatch.fnmatch(r, p) for p in pats)]
    owners.sort(key=lambda role: role == "lead")
    if owners:
        return ", ".join(owners)
    return result_owner(r, project) or "nobody (ask the lead)"


def bash_targets(command, cwd):
    """Best-effort analysis of shell commands.

    Returns (targets, git_write, removed, links, kit_blocked) where:
      - targets: list of (dest_path, cwd, (src_path, cwd) | None)
      - git_write: True if mutating git subcommand is run
      - removed: list of (path, cwd)
      - links: list of (dest_path, cwd)
      - kit_blocked: True if a lead-only kit-* script or unauthorized kit-ping is run
    """
    targets, git_write, shell_vars, removed, links, kit_blocked = [], False, {}, [], [], False
    dirs = []
    command = re.sub(
        r"<<-?\s*['\"]?(\w+)['\"]?([^\n]*)\n.*?\n\s*\1\s*(?=\n|$)",
        r"\2",
        command,
        flags=re.S,
    )
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|<>\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    try:
        tokens = list(lex)
    except ValueError:
        tokens = re.findall(r"[;&|<>\n]+|[^\s;&|<>]+", command)

    segments, seg = [], []
    for tok in tokens:
        if tok.startswith("#") and not seg:
            tok = ""
        if tok and set(tok) <= set(";&|\n"):
            segments.append(seg)
            seg = []
        else:
            seg.append(tok)
    segments.append(seg)

    for seg in segments:
        words, i = [], 0
        while i < len(seg):
            tok = seg[i]
            nxt = seg[i + 1] if i + 1 < len(seg) else None
            if tok and set(tok) <= set("<>&|"):
                writes = ">" in tok and not tok.endswith("&")
                if writes and nxt and nxt != "/dev/null":
                    targets.append((expand(nxt, shell_vars), cwd, None))
                i += 2
                continue
            if re.fullmatch(r"\d", tok) and nxt and nxt[:1] in "<>":
                i += 1
                continue
            if tok.startswith("#"):
                break
            words.append(tok)
            i += 1

        while words and words[0][:1] in "({" and not words[0].startswith("$(") and words[0] != "{}":
            words[0] = words[0][1:]
            if not words[0]:
                words.pop(0)
        if words and words[-1] in (")", "}"):
            words.pop()
        elif words and words[-1].endswith(")") and words[-1].count(")") > words[-1].count("("):
            words[-1] = words[-1][:-1]
        if words and words[0] == "case":
            words = next((words[idx + 1:] for idx, w in enumerate(words) if w.endswith(")")), [])
        elif words and words[0].endswith(")") and "(" not in words[0]:
            words = words[1:]

        assigns = []
        while words and ("=" in words[0] and not words[0].startswith("-") or words[0] in PREFIXES):
            w = words.pop(0)
            assigns.append(w)
            if w in ("timeout", "nice", "nohup", "time", "exec", "env", "sudo", "xargs", "builtin", "command"):
                while words and words[0].startswith("-"):
                    opt = words.pop(0)
                    if opt in ("-n", "-s", "-k", "-u", "-g", "-C", "-I", "-L", "-P") and words:
                        words.pop(0)
                if w == "timeout" and words:
                    words.pop(0)
        if not words:
            for a in assigns:
                name, _, val = a.partition("=")
                if re.fullmatch(r"[A-Za-z_]\w*", name):
                    shell_vars[name] = expand(val, shell_vars)
            continue

        words = [expand(w, shell_vars) for w in words]
        cmd, args = os.path.basename(words[0]), words[1:]
        files, skip, tdir = [], None, None
        for a in args:
            if skip:
                if skip == "-t":
                    tdir = a
                skip = None
            elif a.startswith("--target-directory="):
                tdir = a.split("=", 1)[1]
            elif a.startswith("-"):
                skip = a if a in OPTION_VALUES.get(cmd, ()) else None
            else:
                files.append(a)

        if cmd == "chmod" and files and re.fullmatch(r"[0-7]{3,4}|[ugoa]*[-+=][rwxXst]*", files[0]):
            files = files[1:]

        # Kit scripts: kit-hash is read-only for everyone; kit-ping is allowed for agents
        # ONLY when targeting literally "lead"; kit-start/task/wait/lib are lead-only.
        invoked_kit = None
        kit_args = args
        if re.fullmatch(r"kit-(start|task|wait|lib|ping)(\.sh)?", cmd):
            invoked_kit = cmd
        elif cmd in ("bash", "sh", "zsh", "source", ".") and files and re.fullmatch(
            r"kit-(start|task|wait|lib|ping)(\.sh)?", os.path.basename(files[0])
        ):
            invoked_kit = os.path.basename(files[0])
            kit_args = files[1:]

        if invoked_kit:
            if invoked_kit == "kit-ping":
                if not kit_args or kit_args[0] != "lead":
                    kit_blocked = True
            else:
                kit_blocked = True

        # Also prevent agents from calling Herdr `hc` directly to steer/kill other tabs
        if cmd == "hc" and files and files[0] in ("run", "send", "keys", "kill", "close"):
            kit_blocked = True

        if cmd in ("bash", "sh", "zsh", "eval") and (cmd == "eval" or "-c" in args):
            inner = (
                " ".join(args)
                if cmd == "eval"
                else (args[args.index("-c") + 1] if args.index("-c") + 1 < len(args) else "")
            )
            t2, g2, r2, l2, k2 = bash_targets(inner, cwd)
            targets += t2
            removed += r2
            links += l2
            git_write = git_write or g2
            kit_blocked = kit_blocked or k2

        if cmd in ("cd", "pushd") and files:
            if cmd == "pushd":
                dirs.append(cwd)
            cwd = os.path.join(cwd, os.path.expanduser(files[0]))
        elif cmd == "popd":
            cwd = dirs.pop() if dirs else "$OLDPWD"
        elif cmd in ("rm", "rmdir", "touch", "truncate", "tee", "unlink", "chmod"):
            targets += [(f, cwd, None) for f in files]
            if cmd in ("rm", "rmdir", "unlink"):
                removed += [(f, cwd) for f in files]
        elif cmd in ("cp", "mv", "ln", "install", "rsync", "ditto") and (files or tdir):
            if tdir is not None:
                sources, dest = files, tdir.rstrip("/") + "/"
            else:
                *sources, dest = files
            if cmd == "mv":
                targets += [(s, cwd, None) for s in sources]
                removed += [(s, cwd) for s in sources]
            copy = cmd != "ln"
            dest_dir = os.path.join(cwd, os.path.expanduser(dest))
            if sources and (dest.endswith("/") or os.path.isdir(dest_dir)):
                new = [
                    (
                        os.path.join(dest, os.path.basename(s.rstrip("/"))),
                        cwd,
                        (s, cwd) if copy else None,
                    )
                    for s in sources
                ]
            else:
                new = [(dest, cwd, (sources[0], cwd) if copy and len(sources) == 1 else None)]
            targets += new
            if cmd == "ln":
                links += [(t[0], cwd) for t in new]
        elif cmd in ("sed", "perl") and any(a.startswith("-i") for a in args):
            targets += [(f, cwd, None) for f in files if os.path.isfile(os.path.join(cwd, f))]
        elif cmd == "git":
            sub, idx = None, 0
            while idx < len(args):
                if args[idx] in ("-C", "-c", "--git-dir", "--work-tree"):
                    idx += 2
                elif args[idx].startswith("-"):
                    idx += 1
                else:
                    sub = args[idx]
                    break
            rest = args[idx + 1:]
            plain = [r for r in rest if not r.startswith("-")]
            opts = {r.split("=")[0] for r in rest if r.startswith("-")}
            listing = sub in GIT_LISTING and plain[:1] and plain[0] in GIT_LISTING[sub]
            if sub in ("branch", "tag"):
                changes = BRANCH_WRITES if sub == "branch" else TAG_WRITES
                lists = BRANCH_READS if sub == "branch" else TAG_READS
                listing = not (opts & changes) and (bool(opts & lists) or not plain)
            if sub == "config":
                reads = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin"}
                listing = (
                    any(r in reads for r in rest)
                    or plain[:1] in (["get"], ["list"])
                    or (
                        len(plain) <= 1
                        and not any(
                            r.startswith("-") and r not in ("--global", "--local", "--system")
                            for r in rest
                        )
                    )
                )
            if sub in GIT_WRITES and not listing:
                git_write = True
    return targets, git_write, removed, links, kit_blocked


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def task_order(fn):
    m = re.match(r"(\d+)", fn)
    return (int(m.group(1)) if m else -1, fn)


def passed_in_outbox(r, src, project, checkers=None):
    name = r.split("/")[1]
    tasks = os.path.join(project, TASKS)
    latest = {}  # reviewed path -> (verdict, fingerprints)
    for fn in sorted(os.listdir(tasks) if os.path.isdir(tasks) else [], key=task_order):
        if not fn.endswith(".result.md"):
            continue
        if checkers is not None and result_owner(f"{TASKS}/{fn}", project) not in checkers:
            continue
        try:
            with open(os.path.join(tasks, fn), encoding="utf-8") as f:
                text = f.read()
        except OSError:
            continue
        verdicts = re.findall(r"\*\*Verdict:\*\*\s*\**\s*(PASS|FAIL)\b", text)
        if not verdicts:
            continue
        last = text[text.rfind("**Verdict:**"):]
        prints = {}
        for h, p in re.findall(r"\*\*Fingerprint:\*\*\s*`?([0-9a-f]{64})\s+\*?(.+?)`?\s*$", last, re.M):
            q = rel(p.strip(), project, project)
            if q not in (None, UNKNOWN):
                prints[q] = h
        for block in re.findall(r"\*\*Reviewed:\*\*(.*(?:\n[ \t]*[-*][ \t].*)*)", last):
            items = re.findall(r"`([^`]+)`", block) or re.split(r"[,\s]+", block)
            for item in items:
                item = item.strip().rstrip("/")
                p = rel(item, project, project) if item and item not in ("-", "*") else None
                if p not in (None, UNKNOWN, "."):
                    latest[p] = (verdicts[-1], prints)

    found = []
    for p, (verdict, prints) in latest.items():
        if os.path.basename(p) != name:
            continue
        if not (src == p or src.startswith(p + "/") and r == f"outbox/{name}{src[len(p):]}"):
            continue
        full = os.path.join(project, p)
        if verdict != "PASS":
            found.append("failed")
        elif os.path.isfile(full) and p not in prints:
            found.append("nofp")
        elif os.path.isfile(full) and sha256(full) != prints[p]:
            found.append("changed")
        else:
            found.append(True)

    if True in found:
        return True
    for why in ("changed", "nofp", "failed"):
        if why in found:
            return why
    return False


def who(data):
    role = (
        os.environ.get("AGENT_ROLE")
        or data.get("agentName")
        or data.get("agentType")
        or ""
    ).strip() or "lead"
    if data.get("isSubagent") or data.get("parentConversationId") or data.get("agentId"):
        role = f"helper subagent ({role})"
    return role


def mcp_candidates(tool, args):
    if tool == "call_mcp_tool":
        srv = (
            args.get("ServerName")
            or args.get("serverName")
            or args.get("server_name")
            or args.get("server")
            or ""
        ).strip()
        tn = (
            args.get("ToolName")
            or args.get("toolName")
            or args.get("tool_name")
            or args.get("tool")
            or ""
        ).strip()
        if not srv or not tn:
            return []
        return [f"mcp_{srv}_{tn}", f"mcp__{srv}__{tn}", f"{srv}:{tn}"]
    if tool.startswith("mcp_"):
        # Support matching either single- or double-underscore style patterns
        cands = [tool]
        if tool.startswith("mcp__"):
            cands.append("mcp_" + tool[5:].replace("__", "_", 1))
        else:
            parts = tool[4:].split("_", 1)
            if len(parts) == 2:
                cands.append(f"mcp__{parts[0]}__{parts[1]}")
                cands.append(f"{parts[0]}:{parts[1]}")
        return cands
    return []


def main(data):
    project = resolve_project(data)
    everyone, roles, agent_tools, checkers = load_config(project)
    role = who(data)
    tc = data.get("toolCall") or {}
    tool = tc.get("name", "") or ""
    args = tc.get("args") or {}
    cwd = data.get("cwd") or project

    # Block team agents from spawning subagents/workflows/swarms
    if tool in SUBAGENT_TOOLS and role != "lead":
        block(
            f"Blocked: you are {role}. Team agents work in their own Herdr tab and cannot "
            "spawn subagents, workflows, or swarms. Message the lead if you need help."
        )

    # Guard MCP connectors
    if tool == "call_mcp_tool" or tool.startswith("mcp_"):
        if role == "lead":
            emit_allow()
        cands = mcp_candidates(tool, args)
        if cands and any(fnmatch.fnmatch(c, p) for c in cands for p in agent_tools):
            emit_allow()
        label = cands[0] if cands else tool
        block(
            f"Blocked: you are {role}, and {label} isn't in the team's allowed tools "
            "(.agents/roles.json \"agent_tools\"). The user's personal accounts are off limits "
            "to agents. Message the lead if a task needs this tool."
        )

    command = ""
    if tool == "run_command":
        command = args.get("CommandLine") or args.get("command") or ""
        targets, git_write, removed, links, kit_blocked = bash_targets(command, cwd)
        if role != "lead" and kit_blocked:
            block(
                f"Blocked: you are {role}. Only the lead runs kit-* orchestration scripts "
                "or Herdr tab-control commands (agents may use kit-hash and `kit-ping lead`)."
            )
        if git_write and role != "lead":
            block(
                f"Blocked: you are {role}. Only the lead runs git commands that change files, "
                "history, or settings. Ask the lead instead."
            )
        found = [(rel(p, c, project), rel(*s, project) if s else None) for p, c, s in targets]
        gone = {rel(p, c, project) for p, c in removed}
        if role != "lead" and any(rel(p, c, project) is not None for p, c in links):
            block(
                f"Blocked: you are {role}. Agents don't create links (ln) inside the project: "
                "a link lets writes bypass ownership checks. Copy the file instead."
            )
    elif tool in FILE_TOOLS:
        p = (
            args.get("Path")
            or args.get("TargetFile")
            or args.get("AbsolutePath")
            or args.get("file_path")
            or args.get("path")
        )
        found = [(rel(p, cwd, project), None)] if p else []
        gone = set()
    else:
        emit_allow()

    if any(r == UNKNOWN for r, _ in found):
        if role != "lead":
            block(
                f"Blocked: you are {role}, and the guard can't resolve where this command writes "
                "(path uses $(...), backticks, or an unknown $VAR). Write the path out plainly."
            )
        if "outbox" in command:
            block(
                "Blocked: the guard can't resolve where this command writes and it mentions outbox/. "
                "Write the paths out plainly (e.g. cp working/page-v2.html outbox/)."
            )

    found = [(r, s) for r, s in found if r not in (None, UNKNOWN)]
    paths = [r for r, _ in found]
    if paths and role not in roles:
        block(
            f"Blocked: role '{role}' is not in .agents/roles.json, so it may not modify "
            f"project files. Valid roles: {', '.join(roles)}. Ask the lead."
        )
    for r in paths:
        if not allowed(role, r, everyone, roles, project):
            block(
                f"Blocked: you are {role} and '{r}' belongs to {owner_of(r, roles, project)}. "
                "Don't work around this. If you need a change there, message the lead."
            )

    # outbox/ review + fingerprint gate (applies to everyone, including lead)
    for r, src in found:
        name = r.split("/")[1] if r.startswith("outbox/") else ""
        if not name or r in gone or (name in ("README.txt", "links.md", ".gitkeep") and src is None):
            continue
        if src is None or src in (UNKNOWN, None):
            block(
                f"Blocked: '{r}' can only be filled by copying the reviewed file itself "
                "(e.g. cp working/page-v2.html outbox/). Nobody writes or edits directly inside "
                "outbox/: update the working/ file, get it re-checked, then copy it."
            )
        ok = passed_in_outbox(r, src, project, checkers=checkers)
        if ok == "changed":
            block(
                f"Blocked: '{src}' changed after the checker's PASS (SHA-256 fingerprint mismatch). "
                "It needs a re-check before going into outbox/."
            )
        if ok == "nofp":
            block(
                f"Blocked: the checker's PASS has no fingerprint for '{src}'. Ask the checker to "
                "add **Fingerprint:** <output of agy-kit/bin/kit-hash <file>> under the PASS."
            )
        if ok == "failed":
            block(
                f"Blocked: the latest check of '{src}' is a FAIL (a later result overrides an "
                "earlier PASS). Fix it and get it re-checked first."
            )
        if not ok:
            block(
                f"Blocked: '{src}' has no checker PASS for '{r}'. outbox/ only accepts the exact "
                "file named under **Reviewed:** after **Verdict:** PASS from a listed checker. "
                "Run the review first, or share the working/ path and label it unchecked."
            )

    notes = []
    for r in paths:
        name = r.split("/")[1] if r.startswith("outbox/") and r.count("/") >= 1 else ""
        if not name or r in gone or name in ("README.txt", "links.md", ".gitkeep"):
            continue
        if not re.search(r"-v\d+(\.[^/]*)?$", name):
            stem, ext = os.path.splitext(name)
            if re.fullmatch(r"v\d+", stem):
                hint = f"paper-{stem}{ext}, named after the work, not just {name}"
            else:
                hint = f"{stem}-v2{ext}"
            block(
                f"Blocked: '{name}' in outbox/ needs its version number (e.g. {hint}). "
                "Rename the working/ file too so both share the same name. See WORKFLOW.md section 3."
            )
        base = re.sub(r"-v\d+(\.[^/]*)?$", "", name)
        try:
            with open(os.path.join(project, "AGENTS.md"), encoding="utf-8") as f:
                linked = f"outbox/{base}-v" in f.read()
        except OSError:
            linked = False
        if linked and base not in notes:
            notes.append(base)

    if notes:
        emit_allow(
            "Reminder from the file guard: "
            + ", ".join(notes)
            + " has a published link in AGENTS.md. Republish it to the same link in this step "
            "(WORKFLOW.md section 3) and update outbox/links.md."
        )
    emit_allow()


if __name__ == "__main__":
    data = {}
    try:
        data = json.load(sys.stdin)
        main(data)
    except SystemExit:
        raise
    except Exception as e:
        if who(data) != "lead":
            # Fail closed for agents via valid Antigravity JSON deny (exit 0)
            block(
                f"Blocked: the file guard hit an error ({e}). Usually .agents/roles.json "
                "has a typo. Stop and notify the lead; don't work around it."
            )
        print(f"check_owner.py hook error (allowed for lead to repair roles.json): {e}", file=sys.stderr)
        emit_allow()
