# Official test addendum: corrected combined selection

The corrected validation policy was reselected after the earlier official test results had already been observed. The validation implementation bug and resulting re-selection are therefore disclosed here; these results are not an untouched, pre-registered holdout for the newly selected setting. No test result was used to choose or adjust settings in this run. The previously invalid combined configuration and its fixed control are excluded from the final comparison and retained in `invalidated_history.json`.

The final corrected policy is an experimental TEASER+CALIMERA same-timestep AND combination, not an official combination from either paper. The exact full-precision values were loaded from `corrected_validation/selected_settings.json`. The existing baseline, TEASER, CALIMERA and their valid controls were reused; only the corrected combined policy and its C-matched fixed control were newly evaluated.

| Policy | Setting | Accuracy | Earliness | Mean forwards | CNN MACs/sketch | Latency A ms | Latency B ms | Measurement |
|---|---|---:|---:|---:|---:|---:|---:|---|
| fixed 0.90 baseline | threshold=0.900000000000 | 91.938% | 50.650% | 5.0630 | 749613774 | 12.3345 | 12.3382 | reused prior joint-pass attributed latency; shared CNN work, not independent pass |
| C-tuned fixed | threshold=0.899685561657 | 91.926% | 50.612% | 5.0593 | 749054122 | 12.3253 | 12.3271 | reused prior joint-pass attributed latency; shared CNN work, not independent pass |
| TEASER C-matched fixed | threshold=0.900917708874 | 91.982% | 50.757% | 5.0737 | 751192052 | 12.3605 | 12.3619 | reused prior joint-pass attributed latency; shared CNN work, not independent pass |
| CALIMERA C-matched fixed | threshold=0.958194851875 | 93.656% | 58.603% | 5.8580 | 867318345 | 14.2700 | 14.2718 | reused prior joint-pass attributed latency; shared CNN work, not independent pass |
| selected TEASER (reused) | gamma=100, v=2 | 92.198% | 59.967% | 5.9943 | 887486542 | 14.6050 | 16.8399 | reused prior joint-pass attributed latency; shared CNN work, not independent pass |
| selected CALIMERA (reused) | alpha=0.3 | 93.618% | 56.421% | 5.6402 | 835068773 | 13.7416 | 18.3624 | reused prior joint-pass attributed latency; shared CNN work, not independent pass |
| C-matched fixed for corrected combined | threshold=0.902854204178 | 92.044% | 50.957% | 5.0937 | 754159095 | 12.7265 | 12.7319 | independent sequential measurement |
| Corrected combined (experimental same-timestep AND) | gamma=1, v=3, alpha=1.0 | 92.240% | 56.465% | 5.6451 | 835797209 | 14.0911 | 20.3036 | independent sequential measurement |

The two new policies were run in separate complete sequential passes, with no CNN forward shared between them. Their Latency A is synchronized CNN+softmax/readout; Latency B adds feature D2H/creation and policy decisions. Rendering, input tensor preparation, H2D and data loading are excluded and recorded separately. The prior combined result used shared CNN forwards across eight policies and attributed time per policy; those old latency values are neither independent-run latency nor retained for the invalidated combined policy. Reused latency values for valid prior policies remain labeled as joint-pass attribution.

Paired test-ID comparison of corrected combination minus its C-matched fixed control: accuracy +0.196 pp (95% CI +0.014 to +0.386); earliness +5.508 pp (95% CI +5.310 to +5.698). Bootstrap uses 2,000 paired resamples, seed 20261127.

All new per-sketch results contain 50,000 IDs and are checked against CSV-derived `metrics.json`; each class has 2,500 sketches. See `checks.json`, `environment_and_models.json`, `manifest.json`, and the updated final ZIP. No PDF was created and the VM was not stopped.
