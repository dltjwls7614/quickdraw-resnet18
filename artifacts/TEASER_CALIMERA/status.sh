#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
.venv/bin/python - <<'PY'
import json, pathlib, time
p=pathlib.Path('artifacts/TEASER_CALIMERA/output/state.json')
if not p.exists(): print('state not initialized'); raise SystemExit(0)
s=json.loads(p.read_text()); print('completed:',len(s['completed']))
for k in ['cache','calibration','comparison']:
 print(f'{k}:',s['completed'].get(k,'in progress / pending'))
print('completed cache shards:',sum(k.startswith('cache_shard_') for k in s['completed']))
print('SVM models/fits marked complete:',sum(k.startswith('svm_') for k in s['completed']))
print('KernelRidge fits marked complete:',sum(k.startswith('kr_alpha_') and '_t' in k for k in s['completed']))
nsh=sum(k.startswith('cache_shard_') for k in s['completed']); nsv=sum(k.startswith('svm_') for k in s['completed']); nkr=sum(k.startswith('kr_alpha_') and '_t' in k for k in s['completed'])
stage='cache' if nsh<500 else ('calibration' if 'calibration' not in s['completed'] else ('TEASER SVM fits' if nsv<30 else ('CALIMERA KernelRidge fits' if nkr<54 else ('C comparison' if 'comparison' not in s['completed'] else ('probability shard finalization' if 'cache_probabilities' not in s['completed'] else ('fixed threshold tuning' if 'fixed_threshold_tuning' not in s['completed'] else ('final checks' if 'final_checks' not in s['completed'] else 'complete')))))))
print('current stage:',stage)
print('last state update UTC epoch:',p.stat().st_mtime)
PY
if [[ "$(tail -n 1 artifacts/TEASER_CALIMERA/output/runner.log 2>/dev/null || true)" == *"exit=0"* ]]; then
  tail -n 1 artifacts/TEASER_CALIMERA/output/runner.log
else
  tail -n 8 artifacts/TEASER_CALIMERA/output/runner.log 2>/dev/null || true
fi
