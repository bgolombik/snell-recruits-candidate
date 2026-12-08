#!/bin/bash
# PostToolUse gate: after an Edit/Write of a Python file under src/ or tests/,
# compile it and lint it. A failure is sent back to the model (exit 2 + stderr).
set -u
ROOT="${CLAUDE_PROJECT_DIR:?}"
PY="$ROOT/.venv/bin/python"
FILE=$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))' 2>/dev/null)
case "$FILE" in
  "$ROOT"/src/*.py|"$ROOT"/tests/*.py) ;;
  *) exit 0 ;;
esac
[ -f "$FILE" ] || exit 0
cd "$ROOT" || exit 0
REL=${FILE#"$ROOT"/}
OUT=$( { "$PY" -m py_compile "$REL" && "$ROOT/.venv/bin/ruff" check --quiet "$REL"; } 2>&1 )
if [ $? -ne 0 ]; then
  { echo "Compile or lint failed in $REL. Fix it before continuing:"; echo "$OUT" | tail -n 40; } >&2
  exit 2
fi
exit 0
