#!/usr/bin/env python3
"""Optional PostToolUse syntax check for JavaScript files in Antigravity (`agy`).

To enable in a project, copy to `.agents/hooks/check_js.py` and add a PostToolUse
entry in `.agents/hooks.json` matching `write_file|edit_file`.
"""
import json
import subprocess
import sys


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        print("{}")
        return
    args = (data.get("toolCall") or {}).get("args") or {}
    path = args.get("Path") or args.get("TargetFile") or args.get("file_path") or ""
    if not path.endswith(".js"):
        print("{}")
        return
    try:
        r = subprocess.run(["node", "--check", path], capture_output=True, text=True)
    except FileNotFoundError:
        print("{}")
        return
    if r.returncode != 0:
        msg = f"Edit saved, BUT JavaScript syntax check failed for {path} (node --check):\n{r.stderr}"
        print(json.dumps({"overwriteResult": msg}))
    else:
        print("{}")


if __name__ == "__main__":
    main()
