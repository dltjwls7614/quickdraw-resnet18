#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CHECKPOINT="$ROOT/runs/resnet18_64_seed0_30ep/last.pt"
RESULT_DIR="$ROOT/results/resnet18_64_seed0_30ep_official_test"
ZIP_PATH="$ROOT/quickdraw_resnet18_64_official_test_bundle.zip"
mkdir -p "$RESULT_DIR"

stage="initializing"
record_failure() {
    local rc=$?
    trap - EXIT
    if [[ $rc -ne 0 ]]; then
        {
            printf 'FAILED stage=%s exit_code=%s time=%s\n' "$stage" "$rc" "$(date --iso-8601=seconds)"
            printf 'No training or validation was run. Retry only this evaluation with:\n'
            printf 'tmux new-session -d -s qd_resnet64_test_retry "bash %q"\n' "$ROOT/run_official_test_only.sh"
        } > "$RESULT_DIR/STATUS.txt"
    fi
    return "$rc"
}
trap record_failure EXIT

cd "$ROOT"
source .venv/bin/activate
if [[ ! -s "$CHECKPOINT" ]]; then
    echo "Missing checkpoint: $CHECKPOINT" >&2
    exit 2
fi
if [[ -e "$ZIP_PATH" ]]; then
    echo "Refusing to overwrite existing bundle: $ZIP_PATH" >&2
    exit 2
fi

stage="official_test_evaluate"
printf 'RUNNING stage=%s started=%s checkpoint=%s\n' "$stage" "$(date --iso-8601=seconds)" "$CHECKPOINT" > "$RESULT_DIR/STATUS.txt"
python run.py evaluate --data data --checkpoint "$CHECKPOINT" \
    --out "$RESULT_DIR" --threshold 0.90 --skip-full-sketch-reference \
    > >(tee -a "$RESULT_DIR/evaluation.log") 2>&1 &
eval_pid=$!
printf '%s\n' "$eval_pid" > "$RESULT_DIR/eval.pid"
printf 'EVALUATE_PID=%s started=%s\n' "$eval_pid" "$(date --iso-8601=seconds)" | tee -a "$RESULT_DIR/STATUS.txt"
if wait "$eval_pid"; then
    :
else
    rc=$?
    exit "$rc"
fi

stage="artifact_validation"
python - "$RESULT_DIR" <<'PY'
import csv, json, sys
from pathlib import Path
out = Path(sys.argv[1])
metrics = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
required = ['stopping_accuracy_percent', 'mean_earliness_percent',
            'cumulative_flops_MAC1_mean', 'cumulative_latency_ms_mean']
expected_curve = {str(x) for x in range(10, 101, 10)}
assert metrics['status'] == 'FULL_TEST', metrics.get('status')
assert metrics['test_samples'] == 50000, metrics.get('test_samples')
assert metrics['checkpoint_epoch'] == 30 and metrics['image_size'] == 64
assert metrics['parameters'] == 11186772
assert all(key in metrics for key in required)
assert set(metrics['accuracy_at_observation_percent']) == expected_curve
assert metrics['test_accuracy_curve_pass'].startswith('included separately')
assert metrics['full_sketch_single_forward_pass'] == 'skipped'
with (out / 'per_sketch.csv').open(newline='', encoding='utf-8') as f:
    rows = sum(1 for _ in csv.reader(f)) - 1
assert rows == 50000, rows
md = (out / 'results.md').read_text(encoding='utf-8')
assert 'Test accuracy by observation' in md and 'Final-epoch validation accuracy' in md
assert 'Parameters:' in md
print('Validated FULL_TEST, 50,000 CSV rows, four metrics, 10 test accuracies, parameters, and valid/test separation.')
PY

stage="bundle"
printf 'EVALUATION_COMPLETE; packaging started=%s\n' "$(date --iso-8601=seconds)" > "$RESULT_DIR/STATUS.txt"
python - "$ROOT" "$RESULT_DIR" "$ZIP_PATH" <<'PY'
from pathlib import Path
import sys, zipfile
root, result_dir, zip_path = map(Path, sys.argv[1:])
run_dir = root / 'runs' / 'resnet18_64_seed0_30ep'
paths = [
    run_dir / 'last.pt', run_dir / 'config.json', run_dir / 'history.jsonl',
    run_dir / 'EXPERIMENT_SUMMARY.md', run_dir / 'train.log', run_dir / 'run.log',
    run_dir / 'STATUS.txt',
    result_dir / 'metrics.json', result_dir / 'per_sketch.csv',
    result_dir / 'results.md', result_dir / 'evaluation.log', result_dir / 'STATUS.txt',
    root / 'run.py', root / 'data.py', root / 'README.md', root / 'requirements.txt',
    root / 'run_official_test_only.sh',
]
missing = [str(p) for p in paths if not p.is_file()]
if missing:
    raise SystemExit('Cannot package; missing: ' + ', '.join(missing))
with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
    for path in paths:
        z.write(path, path.relative_to(root))
print(zip_path, zip_path.stat().st_size)
PY
printf 'COMPLETED time=%s zip=%s\n' "$(date --iso-8601=seconds)" "$ZIP_PATH" > "$RESULT_DIR/STATUS.txt"
