#!/usr/bin/env bash
set -euo pipefail
NAME="${1:?usage: stop.sh SESSION_SUFFIX}"; SESSION="b0b4_$NAME"
tmux has-session -t "$SESSION"
tmux send-keys -t "$SESSION" C-c
echo "sent SIGINT; runner saves after its current optimizer step. Check status.sh/log before resuming."
