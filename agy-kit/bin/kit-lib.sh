# Shared helpers for agy-kit/bin/kit-* scripts (sourced, not run directly).
# Every script checks preconditions first and refuses with a plain message instead of half-doing a step.
cd "$(dirname "$0")/../.." || exit 1
command -v python3 >/dev/null 2>&1 || python3() { python "$@"; }
PROJECT="$(pwd -P)"
die() { echo "kit: $*" >&2; exit 1; }

# term_info <name> -> prints "<status> <in-this-project yes|no>", or "gone"
term_info() {
  hc ls --json 2>/dev/null | python3 -c '
import json, os, sys
name, proj = sys.argv[1], sys.argv[2]
try: terms = json.load(sys.stdin).get("terminals", [])
except Exception: terms = []
for t in terms:
    if t.get("name") == name and t.get("state") == "live":
        st = t.get("status")
        st = st.get("state") if isinstance(st, dict) else st
        here = os.path.realpath(t.get("cwd", "")) == proj
        print(st or "unknown", "yes" if here else "no")
        break
else:
    print("gone")' "$1" "$PROJECT"
}

roles_ok() {
  python3 - <<'PY' || die ".agents/roles.json has a problem (see above). Fix it first, then check: python3 -m json.tool .agents/roles.json"
import json, sys
try:
    d = json.load(open(".agents/roles.json", encoding="utf-8"))
except Exception as e:
    sys.exit(f"roles.json doesn't read: {e}")
bad = [k for k, v in list(d.get("roles", {}).items()) + [("everyone", d.get("everyone", []))] if not isinstance(v, list)]
if bad:
    sys.exit(f"roles.json: {', '.join(bad)} must be a list like [\"a/*\"]")
PY
}

status_count() { [ -f agy-kit/STATUS.md ] && wc -l < agy-kit/STATUS.md | tr -d ' ' || echo 0; }
status_since() { tail -n +"$(( $1 + 1 ))" agy-kit/STATUS.md 2>/dev/null; }
