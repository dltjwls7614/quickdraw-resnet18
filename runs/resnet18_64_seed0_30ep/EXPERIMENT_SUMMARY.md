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
