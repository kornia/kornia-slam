#!/bin/bash
# PreToolUse(Bash): block `git commit` when rustfmt would change files.
cmd=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("command",""))')
case "$cmd" in
  *"git commit"*)
    cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
    if ! cargo fmt --all -- --check >/dev/null 2>&1; then
      echo "cargo fmt --all -- --check failed: run cargo fmt --all before committing" >&2
      exit 2
    fi ;;
esac
exit 0
