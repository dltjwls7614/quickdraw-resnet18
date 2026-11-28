#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SESSION="b0b4_official_test"
mkdir -p "$ROOT/artifacts/STOP_SCORE_B0_B4/official_test_2026-11-28/logs"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session already exists: $SESSION"
  exit 1
fi
tmux new-session -d -s "$SESSION" "cd '$ROOT' && .venv/bin/python artifacts/STOP_SCORE_B0_B4/official_test.py run >> artifacts/STOP_SCORE_B0_B4/official_test_2026-11-28/logs/controller.log 2>&1"
sleep 1
if ! tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session exited during startup"
  exit 1
fi
tmux display-message -p -t "$SESSION" 'session=#{session_name} pane=#{pane_current_command}'
"$ROOT/artifacts/STOP_SCORE_B0_B4/test_status.sh"
