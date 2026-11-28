# ResNet-18 QuickDraw results

Status: **FULL_TEST**  
Checkpoint epoch: **30**  
Model selection: **last epoch; no best-epoch selection**  
Parameters: **11,186,772**

## Experiment conditions

- Standard torchvision ResNet-18, 20 classes, no pretraining.
- Input: 64×64; official train split: 1,400,000; epochs: 30.
- Train batch: 512; workers: 4; seed: 0; train precision: BF16; TF32: False.
- Validation: final epoch only, full official valid split, batch 1, FP32, 10%-100% observation curve. The final checkpoint is used.
- Training objective: random k uniform in 1..N; CE weight N / train_mean_N.

## Final-test protocol

- Full test split: 50,000; batch 1, FP32, TF32 False.
- Observe 10%, 20%, ..., 100% of points using `max(1, ceil(N × fraction))`. Stop at the first maximum softmax probability ≥ 0.90; otherwise decide at 100%. Reuse predictions when rounded prefix lengths repeat.
- FLOPs use 1 MAC = 1 FLOP; counted operations: Conv2d and Linear only.
- Latency synchronizes before timing and includes the model, softmax, maximum, and CPU result reads. It excludes rendering/preprocessing, input preparation and GPU transfer. 100 warmup sketches are excluded.

## Required early-stop metrics

| Metric | Result |
|---|---:|
| Stopping Accuracy | 91.94% |
| Mean Earliness (nominal observation fraction) | 50.65% |
| Cumulative FLOPs (MAC=1, mean/sketch) | 749613774 |
| Cumulative Latency (mean/sketch) | 11.8845 ms |

## Test accuracy by observation

This is a separate pass over all test sketches regardless of their early-stop decision. Its runtime (1561.91 s) and FLOPs are not added to the early-stop FLOPs or latency above.

| Observation | Accuracy |
|---:|---:|
| 10% | 36.11% |
| 20% | 55.04% |
| 30% | 68.40% |
| 40% | 77.82% |
| 50% | 83.80% |
| 60% | 88.04% |
| 70% | 91.01% |
| 80% | 93.11% |
| 90% | 94.22% |
| 100% | 94.34% |

## Final-epoch validation accuracy

| Observation | Accuracy |
|---:|---:|
| 10% | 35.89% |
| 20% | 55.19% |
| 30% | 68.37% |
| 40% | 77.82% |
| 50% | 83.70% |
| 60% | 88.02% |
| 70% | 91.05% |
| 80% | 93.08% |
| 90% | 94.35% |
| 100% | 94.41% |

## Artifacts

- Checkpoint: `${PROJECT_ROOT}/runs/resnet18_64_seed0_30ep/last.pt`
- Training config and history: `${PROJECT_ROOT}/runs/resnet18_64_seed0_30ep/config.json`, `${PROJECT_ROOT}/runs/resnet18_64_seed0_30ep/history.jsonl`
- Metrics JSON: `${PROJECT_ROOT}/results/resnet18_64_seed0_30ep_official_test/metrics.json`
- Per-sketch CSV: `${PROJECT_ROOT}/results/resnet18_64_seed0_30ep_official_test/per_sketch.csv`
- Complete-sketch single-forward test pass: skipped.
