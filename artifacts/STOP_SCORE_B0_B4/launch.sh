#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
SUFFIX="${1:-formal}"; SESSION="b0b4_$SUFFIX"
if tmux has-session -t "$SESSION" 2>/dev/null; then echo "session already exists: $SESSION" >&2; exit 1; fi
mkdir -p artifacts/STOP_SCORE_B0_B4/logs
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('artifacts/STOP_SCORE_B0_B4/run_status.json')
if p.exists():
 s=json.loads(p.read_text())
 if s.get('overall_status')=='complete': raise SystemExit('requested pipeline is already complete through freeze')
 if s.get('overall_status')=='running': raise SystemExit('status says pipeline is running; inspect status.sh before launch')
PY
tmux new-session -d -s "$SESSION" -c "$ROOT" 'exec .venv/bin/python artifacts/STOP_SCORE_B0_B4/orchestrate.py'
for _ in $(seq 1 45); do
  PID="$(tmux display-message -p -t "$SESSION" '#{pane_pid}' 2>/dev/null || true)"
  STATE="$(.venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('artifacts/STOP_SCORE_B0_B4/run_status.json')
print(json.loads(p.read_text()).get('stage','') if p.exists() else '')
PY
)"
  CMDLINE="$(ps -o args= -p "$PID" 2>/dev/null || true)"
  if [[ "$CMDLINE" == *orchestrate.py* && -n "$STATE" ]]; then
    echo "confirmed active tmux session=$SESSION pid=$PID stage=$STATE"
    artifacts/STOP_SCORE_B0_B4/status.sh
    exit 0
  fi
  sleep 1
done
echo "tmux session did not report an active pipeline; inspect status and logs" >&2
artifacts/STOP_SCORE_B0_B4/status.sh || true
exit 1
