#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$ROOT/runs/resnet18_64_seed0_30ep"
RESULT_DIR="$ROOT/results/resnet18_64_seed0_30ep"
mkdir -p "$RUN_DIR" "$RESULT_DIR"
exec > >(tee -a "$RUN_DIR/run.log") 2>&1

stage="initializing"
record_failure() {
    rc=$?
    trap - EXIT
    if [[ $rc -ne 0 ]]; then
        {
            printf 'FAILED stage=%s exit_code=%s time=%s\n' "$stage" "$rc" "$(date --iso-8601=seconds)"
            printf 'Resume with: tmux new-session -d -s qd_resnet64_e30_resume "bash %q"\n' "$ROOT/execute_resnet18_64.sh"
            printf 'Training resumes from the last completed checkpoint at %s/last.pt.\n' "$RUN_DIR"
        } | tee "$RUN_DIR/STATUS.txt"
    fi
    exit "$rc"
}
trap record_failure EXIT

cd "$ROOT"
source .venv/bin/activate

cat > "$RUN_DIR/EXPERIMENT_SUMMARY.md" <<'EOF'
# ResNet-18 QuickDraw 64×64: experiment record

## Training

- Architecture: standard torchvision ResNet-18, 20 classes, randomly initialized (`weights=None`).
- Input: 64×64 grayscale raster copied to three channels.
- Official full train split: 1,400,000 sketches; 30 epochs; batch size 512; 4 workers.
- Seed 0; BF16 autocast on the L4; TF32 disabled.
- Optimizer and schedule: AdamW, lr 0.001, weight decay 0.05, 10%-of-steps warmup capped at 1,000 steps, cosine decay; gradient norm clipping 1.0.
- Learning objective: one uniformly sampled prefix per source sketch per epoch, weighted by sketch length / training mean length.
- Full official validation: once after epoch 30, batch 1, FP32, 10%, 20%, ..., 100% observations. The final epoch model is used; there is no best-epoch selection.

## Final test

- Full official test split (50,000); batch 1, FP32; TF32 disabled.
- True early stop at the first observation with maximum softmax probability >= 0.90; otherwise decide at 100%.
- Observation counts are max(1, ceil(N × fraction)) at 10% increments. Repeated prefix lengths reuse the prior prediction.
- Latency starts after synchronization and includes model, softmax, max, and CPU result reads. It excludes rendering/preprocessing, input preparation/transfer, and the excluded warmup sketches.
- FLOPs use 1 MAC = 1 FLOP and count Conv2d + Linear operations only; other operations are excluded.
- Reported metrics: stopping accuracy, nominal-fraction mean earliness, mean cumulative FLOPs, and mean cumulative latency.
- The 10%-100% test accuracy curve is a separate full-test pass and is not added to the early-stop FLOPs/latency. The complete-sketch single-forward test pass is skipped.

## Artifacts

- `config.json`, `history.jsonl`, `last.pt`, `train.log`, `evaluate.log`, `run.log`, `STATUS.txt`
- `metrics.json`, `results.md`, and `per_sketch.csv` under the corresponding results directory.

This is a 64×64, final-epoch-validation, random-prefix experiment. These conditions differ from other team runs and must be stated in comparisons.
EOF

cat > "$RUN_DIR/STATUS.txt" <<EOF
RUNNING stage=train_and_final_validation started=$(date --iso-8601=seconds)
EOF
stage="train_and_final_validation"
train_args=(train --data data --out "$RUN_DIR" --epochs 30 --batch-size 512 --workers 4 --size 64 --seed 0 --val-every 30)
if [[ -f "$RUN_DIR/last.pt" ]]; then
    python run.py "${train_args[@]}" --resume "$RUN_DIR/last.pt" 2>&1 | tee -a "$RUN_DIR/train.log"
else
    python run.py "${train_args[@]}" 2>&1 | tee -a "$RUN_DIR/train.log"
fi
printf 'DONE stage=train_and_final_validation time=%s\n' "$(date --iso-8601=seconds)" | tee "$RUN_DIR/STATUS.txt"

stage="full_test_early_stop"
printf 'RUNNING stage=%s started=%s\n' "$stage" "$(date --iso-8601=seconds)" | tee -a "$RUN_DIR/STATUS.txt"
python run.py evaluate --data data --checkpoint "$RUN_DIR/last.pt" \
    --out "$RESULT_DIR" --threshold 0.90 --early-stop-only 2>&1 | tee -a "$RUN_DIR/evaluate.log"

stage="artifact_check"
python - "$RESULT_DIR/metrics.json" "$RESULT_DIR/per_sketch.csv" "$RESULT_DIR/results.md" <<'PY'
import csv, json, sys
metrics_path, csv_path, markdown_path = sys.argv[1:]
with open(metrics_path, encoding='utf-8') as f:
    metrics = json.load(f)
required = ['stopping_accuracy_percent', 'mean_earliness_percent',
            'cumulative_flops_MAC1_mean', 'cumulative_latency_ms_mean']
if metrics['status'] != 'FULL_TEST' or metrics['test_samples'] != 50000:
    raise SystemExit('Test metrics are not a full 50,000-sketch result')
if (metrics.get('test_accuracy_curve_pass', '').startswith('included separately') is False or
        metrics.get('full_sketch_single_forward_pass') != 'skipped' or
        'accuracy_at_observation_percent' not in metrics or any(k not in metrics for k in required)):
    raise SystemExit('Required metrics/accuracy curve are incomplete or full-sketch pass was not skipped')
if metrics.get('checkpoint_epoch') != 30 or metrics.get('image_size') != 64:
    raise SystemExit('Metrics do not match the required final epoch and input resolution')
with open(csv_path, newline='', encoding='utf-8') as f:
    rows = sum(1 for _ in csv.reader(f)) - 1
if rows != 50000:
    raise SystemExit(f'Per-sketch CSV has {rows} rows, expected 50000')
with open(markdown_path, encoding='utf-8') as f:
    markdown = f.read()
if 'Test accuracy by observation' not in markdown or 'Parameters:' not in markdown:
    raise SystemExit('Readable results summary is missing the accuracy table or parameter count')
print('Artifact check passed:', metrics_path, markdown_path, csv_path, 'rows=', rows)
PY

cat >> "$RUN_DIR/EXPERIMENT_SUMMARY.md" <<EOF

## Completed results

- Finished at: $(date --iso-8601=seconds)
- Final checkpoint: \`$RUN_DIR/last.pt\` (epoch 30; not selected by best-epoch comparison)
- Validation history and training conditions: \`$RUN_DIR/history.jsonl\`, \`$RUN_DIR/config.json\`
- Test metrics: \`$RESULT_DIR/metrics.json\`
- Readable test summary: \`$RESULT_DIR/results.md\`
- Per-sketch results: \`$RESULT_DIR/per_sketch.csv\`
EOF
stage="complete"
printf 'COMPLETED time=%s\n' "$(date --iso-8601=seconds)" | tee "$RUN_DIR/STATUS.txt"
