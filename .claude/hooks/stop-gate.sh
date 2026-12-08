#!/bin/bash
# Stop gate: a turn may not end while the tree fails to compile, lint, or pass
# its unit tests. Offline and fast (no model calls). Loop guard: if a previous
# stop hook already forced a continuation, let the turn end so it cannot spin.
set -u
ROOT="${CLAUDE_PROJECT_DIR:?}"
PY="$ROOT/.venv/bin/python"
ACTIVE=$("$PY" -c 'import json,sys; print(json.load(sys.stdin).get("stop_hook_active", False))' 2>/dev/null)
[ "$ACTIVE" = "True" ] && exit 0
cd "$ROOT" || exit 0
OUT=$( { "$PY" -m compileall -q src tests \
  && "$ROOT/.venv/bin/ruff" check --quiet src tests \
  && "$PY" -m unittest discover -s tests -q; } 2>&1 )
if [ $? -ne 0 ]; then
  { echo "Stop gate failed (compile, ruff, or unit tests). Fix before finishing:"; echo "$OUT" | tail -n 60; } >&2
  exit 2
fi
exit 0
