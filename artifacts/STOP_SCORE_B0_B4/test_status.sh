#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/artifacts/STOP_SCORE_B0_B4/official_test_2026-11-28"
echo "session:"
tmux display-message -p -t b0b4_official_test 'active (#{pane_current_command})' 2>/dev/null || echo "inactive"
echo "pipeline:"
if [[ -f "$OUT/stages/pipeline_status.json" ]]; then cat "$OUT/stages/pipeline_status.json"; else echo "not started"; fi
if [[ -f "$OUT/logs/extract_test.log" ]]; then
  .venv/bin/python - "$OUT/stages/pipeline_status.json" "$OUT/logs/extract_test.log" <<'PY'
import json,sys,time
from pathlib import Path
state=Path(sys.argv[1]); log=Path(sys.argv[2])
try: started=json.loads(state.read_text()).get('started_epoch',time.time())
except Exception: started=time.time()
rows=[]
for line in log.read_text().splitlines():
    try:
        x=json.loads(line)
        if x.get('split')=='test' and x.get('group')=='test': rows.append(x)
    except Exception: pass
if rows:
    x=rows[-1]; rate=x['sketch_s']; done=x['done']; total=x['group_total']; elapsed=x['elapsed_s']
    print(f"extract progress: {done}/{total} ({done/total:.1%}), rate={rate:.1f} sketches/s, elapsed={elapsed/60:.1f} min, ETA={(total-done)/rate/60:.1f} min")
PY
fi
echo "test shards:"
find "$ROOT/artifacts/STOP_SCORE_B0_B4/cache/full" -path '*/test/test/*.npz' -type f 2>/dev/null | wc -l
echo "latest log lines:"
for f in "$OUT/logs/controller.log" "$OUT/logs/extract_test.log" "$OUT/logs/evaluate.log" "$OUT/logs/verify.log"; do
  if [[ -f "$f" ]]; then echo "--- ${f##*/}"; tail -n 4 "$f"; fi
done
