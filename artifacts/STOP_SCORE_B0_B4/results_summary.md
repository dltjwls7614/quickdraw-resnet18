# B0–B4 execution summary

Completed stages: train logits 1,400,000; valid logits 50,000 (model_selection 10,000, screening 20,000, calibration 20,000); 12 heads × 2,563 updates; screening/calibration 13 policies; settings frozen. Test extraction and evaluation were not run.

## Head checkpoints selected on model_selection BCE

| Condition | Seed | Updates | Best BCE | Best step | Checkpoint |
|---|---:|---:|---:|---:|---|
| B1 | 0 | 2,563 | 0.300024 | 2400 | checkpoints/B1/seed0/best.pt |
| B1 | 1 | 2,563 | 0.298514 | 2400 | checkpoints/B1/seed1/best.pt |
| B1 | 2 | 2,563 | 0.298412 | 2200 | checkpoints/B1/seed2/best.pt |
| B2 | 0 | 2,563 | 0.296354 | 2400 | checkpoints/B2/seed0/best.pt |
| B2 | 1 | 2,563 | 0.294961 | 2400 | checkpoints/B2/seed1/best.pt |
| B2 | 2 | 2,563 | 0.297457 | 2200 | checkpoints/B2/seed2/best.pt |
| B3 | 0 | 2,563 | 0.260554 | 2200 | checkpoints/B3/seed0/best.pt |
| B3 | 1 | 2,563 | 0.261031 | 2400 | checkpoints/B3/seed1/best.pt |
| B3 | 2 | 2,563 | 0.260915 | 2200 | checkpoints/B3/seed2/best.pt |
| B4 | 0 | 2,563 | 0.258110 | 2200 | checkpoints/B4/seed0/best.pt |
| B4 | 1 | 2,563 | 0.260227 | 2400 | checkpoints/B4/seed1/best.pt |
| B4 | 2 | 2,563 | 0.258352 | 2400 | checkpoints/B4/seed2/best.pt |

## Frozen AGC thresholds

Values are thresholds at 10% through 100%; — means AGC did not allow that stop. All seeds are retained. For every policy, fixed-sequence calibration accepted reveals 100% down through 30%, rejected 20%, then stopped the sequence before testing 10%. 100% remains the forced final decision. Per-reveal counts and p-values are stored in calibration_B*.json.

| Policy | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% | 20% rejection p-value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | — | — | 0.955 | 0.948 | 0.935 | 0.899 | 0.866 | 0.844 | 0.685 | 0.000 | 0.278259 |
| B1/seed0 | — | — | 0.943 | 0.949 | 0.945 | 0.948 | 0.922 | 0.921 | 0.747 | 0.000 | 0.086442 |
| B1/seed1 | — | — | 0.950 | 0.951 | 0.948 | 0.940 | 0.933 | 0.917 | 0.741 | 0.000 | 0.420139 |
| B1/seed2 | — | — | 0.950 | 0.948 | 0.947 | 0.941 | 0.950 | 0.889 | 0.748 | 0.000 | 0.182577 |
| B2/seed0 | — | — | 0.949 | 0.946 | 0.944 | 0.934 | 0.935 | 0.905 | 0.737 | 0.000 | 0.442235 |
| B2/seed1 | — | — | 0.960 | 0.944 | 0.943 | 0.940 | 0.935 | 0.921 | 0.780 | 0.000 | 0.177356 |
| B2/seed2 | — | — | 0.952 | 0.943 | 0.940 | 0.939 | 0.930 | 0.921 | 0.752 | 0.000 | 0.140088 |
| B3/seed0 | — | — | 0.956 | 0.958 | 0.957 | 0.956 | 0.966 | 0.959 | 0.923 | 0.000 | 0.359328 |
| B3/seed1 | — | — | 0.949 | 0.959 | 0.958 | 0.954 | 0.959 | 0.969 | 0.914 | 0.000 | 0.061736 |
| B3/seed2 | — | — | 0.959 | 0.955 | 0.962 | 0.958 | 0.949 | 0.975 | 0.921 | 0.000 | 0.134168 |
| B4/seed0 | — | — | 0.963 | 0.950 | 0.950 | 0.961 | 0.955 | 0.947 | 0.942 | 0.000 | 0.138972 |
| B4/seed1 | — | — | 0.960 | 0.953 | 0.959 | 0.954 | 0.954 | 0.957 | 0.930 | 0.000 | 0.133156 |
| B4/seed2 | — | — | 0.959 | 0.951 | 0.961 | 0.953 | 0.956 | 0.957 | 0.923 | 0.000 | 0.189548 |

Frozen settings: stages/frozen_settings.json (SHA256 b2bee8867b1adb995a11ab51eadcc064f8f4f34de494cfd880d948c49c2dbbfe).
