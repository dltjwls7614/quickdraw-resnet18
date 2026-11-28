#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec "$ROOT/artifacts/STOP_SCORE_B0_B4/launch.sh" "${1:-formal}"
