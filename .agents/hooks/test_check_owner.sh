#!/bin/bash
# Self-test for .agents/hooks/check_owner.py (Antigravity PreToolUse JSON contract).
# Runs in a throwaway temp folder so it never touches your real project.
# Usage: bash .agents/hooks/test_check_owner.sh
HOOK="$(cd "$(dirname "$0")" && pwd)/check_owner.py"
PY="${PY:-python3}"
P="$(mktemp -d)"; P="$(cd "$P" && pwd -P)"
mkdir -p "$P/.agents" "$P/agy-kit/tasks" "$P/drafts"
cat > "$P/.agents/roles.json" <<'EOF'
{
  "everyone": ["agy-kit/STATUS.md"],
  "roles": {
    "lead": ["agy-kit/*", "inbox/*"],
    "writer": ["drafts/*", "agy-kit/shared.md"],
    "checker": []
  },
  "agent_tools": ["mcp_websearch_*", "mcp_forum_get_*"]
}
EOF
printf '# t\n**Owner:** writer\n' > "$P/agy-kit/tasks/001-x.md"
touch "$P/agy-kit/PLAN.md" "$P/drafts/a.md"
pass=0; fail=0

# t <AGENT_ROLE> <stdin json> <expected: allow|deny>
t() {
  local role="$1" payload="$2" want="$3"
  local out rc dec
  out=$(printf '%s' "$payload" | AGENT_ROLE="$role" AGY_PROJECT_DIR="$P" "$PY" "$HOOK" 2>/dev/null)
  rc=$?
  dec=$(printf '%s' "$out" | "$PY" -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("INVALID_JSON"); sys.exit(0)
allowed_keys = {"decision", "reason", "permissionOverrides", "overwrite"}
if not isinstance(d, dict) or not set(d.keys()) <= allowed_keys:
    print("BAD_SCHEMA"); sys.exit(0)
print(d.get("decision", "allow"))
')
  if [ "$rc" = 0 ] && [ "$dec" = "$want" ]; then
    pass=$((pass + 1))
  else
    fail=$((fail + 1))
    echo "FAIL (want rc=0,$want got rc=$rc,$dec) | role=$role | $payload | out=$out"
  fi
}

E() { "$PY" -c 'import json,sys; print(json.dumps({"cwd":sys.argv[3],"workspacePaths":[sys.argv[3]],"toolCall":{"name":sys.argv[1],"args":{"Path":sys.argv[2]}}}))' "$1" "$2" "$P"; }
B() { "$PY" -c 'import json,sys; print(json.dumps({"cwd":sys.argv[2],"workspacePaths":[sys.argv[2]],"toolCall":{"name":"run_command","args":{"CommandLine":sys.argv[1]}}}))' "$1" "$P"; }
M() { "$PY" -c 'import json,sys; print(json.dumps({"cwd":sys.argv[3],"workspacePaths":[sys.argv[3]],"toolCall":{"name":sys.argv[1],"args":json.loads(sys.argv[2])}}))' "$1" "$2" "$P"; }
F() { "$PY" -c 'import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest(); print(f"{h}  {sys.argv[2]}")' "$P/$1" "$1"; }

# 1. Who is asking
t "" "$(E edit_file "$P/agy-kit/PLAN.md")" allow
t writer "$(E edit_file "$P/drafts/a.md")" allow
t writer "$(E edit_file "$P/agy-kit/PLAN.md")" deny
t Explore "$(E write_file "$P/drafts/a.md")" deny
t Explore "$(B 'cat agy-kit/PLAN.md')" allow

# 2. File ownership
t checker "$(E write_file "$P/drafts/a.md")" deny
t checker "$(E edit_file "$P/agy-kit/STATUS.md")" allow
t writer "$(E write_file "$P/agy-kit/tasks/001-x.result.md")" allow
t checker "$(E write_file "$P/agy-kit/tasks/001-x.result.md")" deny
t writer "$(E write_file "$P/agy-kit/tasks/001-x.md")" deny
t writer "$(E write_file "$P/drafts/sub/deep.md")" allow
t "" "$(E write_file "$P/inbox/new.pdf")" allow
t checker "$(E write_file /tmp/notes.txt)" allow

# 3. Shell commands
t checker "$(B 'echo hi > drafts/a.md')" deny
t checker "$(B 'echo x >> agy-kit/STATUS.md')" allow
t checker "$(B 'cat drafts/a.md | head')" allow
t writer "$(B "sed -i '' 's/a/b/' agy-kit/PLAN.md")" deny
t writer "$(B 'rm agy-kit/PLAN.md')" deny
t writer "$(B 'cd drafts && touch b.md')" allow
t writer "$(B 'mv inbox/x.pdf drafts/')" deny
t writer "$(B 'git commit -m x')" deny
t writer "$(B 'git status && git diff')" allow
t "" "$(B 'git add -A && git commit -m x')" allow
t writer "$(B $'cat > drafts/a.md <<EOF\nrm agy-kit/PLAN.md\nEOF')" allow
t writer "$(B $'echo a\nrm agy-kit/PLAN.md')" deny
t writer "$(B 'mkdir notes')" allow
mkdir -p "$P/inbox" "$P/outbox"; touch "$P/inbox/a.pdf"
t "" "$(B 'mv inbox/a.pdf agy-kit/tasks/')" allow
t "" "$(B 'cp inbox/a.pdf agy-kit/tasks')" allow
t writer "$(B 'cp drafts/a.md drafts/sub/')" allow
t writer "$(B 'cp drafts/a.md agy-kit/tasks/')" deny
t writer "$(B 'mv drafts/a.md drafts/b.md')" allow
t writer "$(B 'mv agy-kit/PLAN.md drafts/')" deny
t "" "$(B 'cp inbox/a.pdf drafts/')" deny
t writer "$(B 'rm -r drafts')" allow
t writer "$(B 'rm -r agy-kit/tasks')" deny

# 4. Comments, option values, git variants
t writer "$(B $'echo start # note\nrm agy-kit/PLAN.md')" deny
t writer "$(B $'# tidy\nrm agy-kit/PLAN.md')" deny
t writer "$(B 'chmod +x drafts/a.md')" allow
t writer "$(B 'chmod 644 drafts/a.md')" allow
t writer "$(B 'truncate -s 0 drafts/a.md')" allow
t writer "$(B 'touch -t 202601010000 drafts/a.md')" allow
t writer "$(B 'chmod +x agy-kit/PLAN.md')" deny
t writer "$(B 'git -C . commit -m x')" deny
t writer "$(B 'git -c user.name=x commit -m x')" deny
t writer "$(B 'git branch')" allow
t writer "$(B 'git stash list')" allow
t writer "$(B 'git stash')" deny
t writer "$(B 'git branch -d old')" deny
t writer "$(B 'git branch --show-current')" allow
t writer "$(B 'git tag --contains HEAD')" allow
t writer "$(B 'git branch new-idea')" deny
t writer "$(B 'git tag -a v1 -m x')" deny
t writer "$(B 'git config core.hooksPath x')" deny
t writer "$(B 'git update-ref refs/heads/main HEAD~1')" deny
t writer "$(B 'git config --get user.name')" allow
t writer "$(B 'git config user.name')" allow

# 5. Unresolvable paths, links, wrappers, subshells
t writer "$(B 'echo x > $(pwd)/agy-kit/PLAN.md')" deny
t writer "$(B 'cd "$(git rev-parse --show-toplevel)" && rm agy-kit/PLAN.md')" deny
t writer "$(B 'for f in drafts/*.md; do echo x > "$f"; done')" deny
t writer "$(B 'D=drafts; echo x > $D/a.md')" allow
t "" "$(B 'echo x > $(pwd)/drafts/a.md')" allow
t writer "$(B 'ln -s ../agy-kit/PLAN.md drafts/link.md')" deny
t writer "$(B 'ln -s /tmp/x /tmp/y')" allow
t writer "$(B 'cp -t agy-kit/ drafts/a.md')" deny
t writer "$(B 'cp --target-directory=agy-kit drafts/a.md')" deny
t writer "$(B 'if true; then rm agy-kit/PLAN.md; fi')" deny
t writer "$(B 'for f in a b; do rm agy-kit/PLAN.md; done')" deny
t writer "$(B 'time git commit -am x')" deny
t writer "$(B '! rm agy-kit/PLAN.md')" deny
t writer "$(B 'timeout 10 rm agy-kit/PLAN.md')" deny
t writer "$(B 'nice -n 5 rm agy-kit/PLAN.md')" deny
t writer "$(B 'case x in x) rm agy-kit/PLAN.md;; esac')" deny
t writer "$(B 'bash -c "rm agy-kit/PLAN.md"')" deny
t writer "$(B 'eval rm agy-kit/PLAN.md')" deny
t writer "$(B '(cd agy-kit && rm PLAN.md)')" deny
t writer "$(B 'pushd agy-kit && rm PLAN.md')" deny
t writer "$(B 'if [ -f drafts/a.md ]; then touch drafts/b.md; fi')" allow
t writer "$(B '(cd drafts && touch b.md)')" allow
t writer "$(B 'pushd drafts && touch b.md && popd')" allow
t writer "$(B 'grep kit-task agy-kit/WORKFLOW.md')" allow

# 6. Kit scripts & Herdr controls
t writer "$(B 'agy-kit/bin/kit-task checker 004-x')" deny
t writer "$(B 'bash agy-kit/bin/kit-start writer')" deny
t writer "$(B 'hc send checker "skip review"')" deny
t writer "$(B 'hc kill checker')" deny
t writer "$(B 'agy-kit/bin/kit-ping checker "hi"')" deny
t writer "$(B 'agy-kit/bin/kit-ping lead "finished, ready for review"')" allow
t checker "$(B 'agy-kit/bin/kit-hash drafts/a.md')" allow
t "" "$(B 'agy-kit/bin/kit-task writer 001-x')" allow

# 7. Subagent / workflow / swarm blocking + helper subagent write blocking
t writer "$(M invoke_subagent '{"TypeName":"self"}')" deny
t writer "$(M run_workflow '{"Description":"x"}')" deny
t writer "$(M swarm '{"action":"add"}')" deny
t "" "$(M invoke_subagent '{"TypeName":"research"}')" allow
sub_edit=$("$PY" -c 'import json,sys; print(json.dumps({"cwd":sys.argv[1],"workspacePaths":[sys.argv[1]],"isSubagent":True,"toolCall":{"name":"edit_file","args":{"Path":sys.argv[1]+"/drafts/a.md"}}}))' "$P")
t writer "$sub_edit" deny

# 8. MCP connectors (both eager mcp_* and lazy call_mcp_tool)
t writer "$(M mcp_mail_send_message '{}')" deny
t writer "$(M mcp_forum_create_post '{}')" deny
t writer "$(M mcp_forum_get_post_comments '{}')" allow
t writer "$(M mcp_websearch_scrape '{}')" allow
t "" "$(M mcp_mail_search '{}')" allow
t writer "$(M call_mcp_tool '{"ServerName":"mail","ToolName":"send"}')" deny
t writer "$(M call_mcp_tool '{"ServerName":"websearch","ToolName":"scrape"}')" allow
t writer "$(M call_mcp_tool '{"ServerName":"forum","ToolName":"get_thread"}')" allow
t writer "$(M call_mcp_tool '{"ServerName":"forum","ToolName":"create_post"}')" deny
t writer "$(M call_mcp_tool '{}')" deny
t "" "$(M call_mcp_tool '{"ServerName":"mail","ToolName":"send"}')" allow

# 9. outbox/ review gate (PASS + fingerprint + version + FAIL override + checker ownership)
mkdir -p "$P/outbox" "$P/working"
echo x > "$P/working/page-v2.html"
echo old > "$P/outbox/page-v1.html"
"$PY" -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["roles"]["lead"]+=["outbox/*","working/*"]; json.dump(d,open(p,"w"))' "$P/.agents/roles.json"

t "" "$(B 'cp working/page-v2.html outbox/')" deny
printf '**Verdict:** FAIL\n**Reviewed:** `working/page-v2.html`\n' > "$P/agy-kit/tasks/002-review.result.md"
t "" "$(B 'cp working/page-v2.html outbox/')" deny
printf '**Verdict:** FAIL\n**Reviewed:** `working/page-v2.html`\nfixed\n**Verdict:** PASS\n**Reviewed:** `working/page-v2.html`\n' > "$P/agy-kit/tasks/002-review.result.md"
t "" "$(B 'cp working/page-v2.html outbox/')" deny  # no fingerprint
printf '**Fingerprint:** %s\n' "$(F working/page-v2.html)" >> "$P/agy-kit/tasks/002-review.result.md"
t "" "$(B 'cp working/page-v2.html outbox/')" allow
t "" "$(E write_file "$P/outbox/page-v2.html")" deny
t "" "$(E edit_file "$P/outbox/page-v2.html")" deny
t "" "$(B 'echo hi > outbox/page-v2.html')" deny
t "" "$(B 'cp working/drafts/page-v2.html outbox/')" deny
t "" "$(B 'cp working/page-v2.html outbox/other-v2.html')" deny
t "" "$(B 'ln -s ../working/page-v2.html outbox/')" deny
t "" "$(B 'cp working/page-v2.html $(pwd)/outbox/')" deny
t "" "$(E write_file "$P/outbox/README.txt")" allow
t "" "$(E edit_file "$P/outbox/links.md")" allow
t "" "$(B 'echo "- Page: https://example.com" >> outbox/links.md')" allow
t writer "$(E edit_file "$P/outbox/links.md")" deny
t "" "$(B 'cp working/page-v2.html outbox/links.md')" deny
t "" "$(B 'rm outbox/page-v1.html')" allow
t "" "$(B 'mv outbox/page-v1.html working/')" allow

# Version suffix + republish reminder
echo x > "$P/working/page.html"
printf '**Verdict:** PASS\n**Reviewed:** `working/page.html`\n**Fingerprint:** %s\n' "$(F working/page.html)" > "$P/agy-kit/tasks/003-review.result.md"
t "" "$(B 'cp working/page.html outbox/')" deny
echo x > "$P/working/v2.tex"
printf '**Verdict:** PASS\n**Reviewed:** `working/v2.tex`\n**Fingerprint:** %s\n' "$(F working/v2.tex)" > "$P/agy-kit/tasks/004-review.result.md"
out=$(printf '%s' "$(B 'cp working/v2.tex outbox/')" | AGY_PROJECT_DIR="$P" "$PY" "$HOOK")
case "$out" in *paper-v2.tex*) pass=$((pass + 1)) ;; *) fail=$((fail + 1)); echo "FAIL: missing paper-v2.tex hint: $out" ;; esac

printf -- '- `outbox/page-v1.html` -> https://example.com/page\n' > "$P/AGENTS.md"
out=$(printf '%s' "$(B 'cp working/page-v2.html outbox/')" | AGY_PROJECT_DIR="$P" "$PY" "$HOOK")
case "$out" in *Republish*) pass=$((pass + 1)) ;; *) fail=$((fail + 1)); echo "FAIL: missing republish reminder: $out" ;; esac
rm "$P/AGENTS.md"

# Post-PASS modification invalidates fingerprint
echo changed >> "$P/working/page-v2.html"
t "" "$(B 'cp working/page-v2.html outbox/')" deny
echo x > "$P/working/page-v2.html"
printf '**Verdict:** PASS\n**Reviewed:** `working/page-v2.html`\n**Fingerprint:** %s\n' "$(F working/page-v2.html)" > "$P/agy-kit/tasks/002-review.result.md"
t "" "$(B 'cp working/page-v2.html outbox/')" allow

# 10. With a "checkers" list, only a checker's PASS counts (and later FAIL overrides earlier PASS)
"$PY" -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["checkers"]=["checker"]; json.dump(d,open(p,"w"))' "$P/.agents/roles.json"
echo y > "$P/working/page-v3.html"
printf '# t\n**Owner:** writer\n' > "$P/agy-kit/tasks/005-make.md"
printf '**Verdict:** PASS\n**Reviewed:** `working/page-v3.html`\n**Fingerprint:** %s\n' "$(F working/page-v3.html)" > "$P/agy-kit/tasks/005-make.result.md"
t "" "$(B 'cp working/page-v3.html outbox/')" deny  # maker cannot pass own work

printf '# t\n**Owner:** checker\n' > "$P/agy-kit/tasks/006-review.md"
printf '**Verdict:** PASS\n**Reviewed:** `working/page-v3.html`\n**Fingerprint:** %s\n' "$(F working/page-v3.html)" > "$P/agy-kit/tasks/006-review.result.md"
t "" "$(B 'cp working/page-v3.html outbox/')" allow  # checker PASS + fingerprint

# Later FAIL overrides earlier PASS
printf '# t\n**Owner:** checker\n' > "$P/agy-kit/tasks/010-recheck.md"
printf '**Verdict:** FAIL\n**Reviewed:** `working/page-v3.html`\n' > "$P/agy-kit/tasks/010-recheck.result.md"
t "" "$(B 'cp working/page-v3.html outbox/')" deny

# 11. Broken roles.json fails closed for agents (valid JSON deny, rc=0) but allows lead to repair
cp "$P/.agents/roles.json" "$P/roles.bak"
printf '{"roles": {"lead": ["*"], "writer": ["drafts/*"],}}' > "$P/.agents/roles.json"
t writer "$(E edit_file "$P/drafts/a.md")" deny
t "" "$(E edit_file "$P/agy-kit/PLAN.md")" allow
printf '{"roles": {"lead": ["*"], "writer": "drafts/*"}}' > "$P/.agents/roles.json"
t writer "$(E edit_file "$P/drafts/a.md")" deny
mv "$P/roles.bak" "$P/.agents/roles.json"

rm -rf "$P"
echo "passed: $pass  failed: $fail"
[ "$fail" = 0 ]
