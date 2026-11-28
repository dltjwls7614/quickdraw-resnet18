#!/usr/bin/env bash
set -euo pipefail
SESSION="b0b4_official_test"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux send-keys -t "$SESSION" C-c
  echo "sent SIGINT to $SESSION; active shard is atomic and completed shards are reusable"
else
  echo "no active session: $SESSION"
fi
