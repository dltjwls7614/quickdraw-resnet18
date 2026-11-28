#!/usr/bin/env bash
set -euo pipefail
pid=$(pgrep -f '[p]ython -u artifacts/TEASER_CALIMERA/runner.py' || true)
if [[ -z "$pid" ]]; then echo 'No active runner process.'; exit 0; fi
kill -INT "$pid"
echo "SIGINT sent to runner PID $pid; wait for it to exit before resuming. Completed shards/models remain committed; current atomic unit may restart."
