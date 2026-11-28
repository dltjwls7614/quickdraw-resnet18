#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p artifacts/TEASER_CALIMERA/output
exec 9>artifacts/TEASER_CALIMERA/output/runner.lock
flock -n 9 || { echo 'Runner already owns the experiment lock.'; exit 2; }
echo "started $(date -u +%FT%TZ)" >> artifacts/TEASER_CALIMERA/output/runner.log
set +e
.venv/bin/python -u artifacts/TEASER_CALIMERA/runner.py 2>&1 | tee -a artifacts/TEASER_CALIMERA/output/runner.log
rc=${PIPESTATUS[0]}
if [[ "$rc" -eq 0 ]]; then
  set -e
  .venv/bin/python artifacts/TEASER_CALIMERA/enrich_cache_probabilities.py
  .venv/bin/python artifacts/TEASER_CALIMERA/tune_fixed_threshold.py
  .venv/bin/python artifacts/TEASER_CALIMERA/final_checks.py
fi
echo "finished $(date -u +%FT%TZ) exit=$rc" >> artifacts/TEASER_CALIMERA/output/runner.log
exit "$rc"
