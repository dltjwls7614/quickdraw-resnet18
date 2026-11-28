# TEASER / CALIMERA validation follow-up

All results below use the existing frozen ResNet validation cache on the same C split (20,000 sketches). C results are tuning results, not final generalization performance. No test data was opened. The TEASER+CALIMERA policy is an experimental same-timestep AND combination, not a paper’s official combination.

## Correction to the previous selection statement

C fixed-0.90 stopping accuracy is 91.800%. Candidates do meet that accuracy: TEASER gamma=100, v=2 reaches 91.855%, and CALIMERA alpha=0.3 reaches 93.645%. The previous “no qualifying candidate” statement was imprecise: it meant no TEASER/CALIMERA candidate both met 91.800% and had lower earliness than fixed-0.90. The C-tuned fixed threshold is 0.89968556, 91.800% accuracy and 50.673% earliness.

## Selected settings

| Policy | Setting | Accuracy | Mean earliness | CNN forwards | CNN MACs / sketch | Harmonic mean |
|---|---|---:|---:|---:|---:|---:|
| baseline maxprob >= 0.90 | max probability >= 0.90 | 91.800% | 50.703% | 5.0682 | 750377744 | 0.641469 |
| fixed_C_tuned | threshold=0.899685562 | 91.800% | 50.673% | 5.0652 | 749933575 | 0.641723 |
| TEASER gamma=100, v=2 | gamma=100, v=2 | 91.855% | 59.821% | 5.9795 | 885301235 | 0.559039 |
| CALIMERA alpha=0.3 | alpha=0.3 | 93.645% | 56.452% | 5.6434 | 835539592 | 0.594494 |
| COMBINED gamma=100, v=1, alpha=1 | gamma=100, v=1, alpha=1 | 92.030% | 61.324% | 6.1295 | 907502241 | 0.544635 |

## Matched-accuracy fixed-threshold controls

| Selected policy | Policy accuracy | Matched threshold | Control accuracy | Control earliness | Earliness gain vs control |
|---|---:|---:|---:|---:|---:|
| TEASER | 91.855% | 0.900917709 | 91.855% | 50.808% | -9.014% |
| CALIMERA | 93.645% | 0.958194852 | 93.645% | 58.548% | +2.096% |
| COMBINED | 92.030% | 0.905893445 | 92.030% | 51.335% | -9.989% |

Matched controls choose the least-earliness max-softmax threshold among all observed C confidence breakpoints that attain at least the selected policy’s accuracy. Negative gain means the policy is slower. None of the selected learned policies improves earliness over its matched fixed-threshold control.

## Interpretation and costs

The combined policy is more conservative because both current-step conditions must hold. Relative to selected TEASER it raises accuracy from 91.855% to 92.030% (+0.175 percentage points) while raising earliness from 59.821% to 61.324% (+1.503 points). Relative to selected CALIMERA it has lower accuracy (92.030% vs 93.645%) and later stopping (61.324% vs 56.453%). Thus the combination does not outperform the individual policies overall; versus TEASER it trades more observation for a small accuracy rise.

CNN MACs count one MAC as one FLOP and use distinct actual rendered prefixes; mean forward count and MACs exclude SVM, calibration, and KernelRidge overhead. Their extra CPU inference costs were not profiled. Cache simulation time is not online inference latency. Frozen ResNet accuracy by observation point is unchanged by changing only the stopping policy; policies select a different point on that existing accuracy curve. Actual latency measurement belongs to the later fixed-setting formal test stage.

All candidates, including lower-accuracy candidates, are in `all_candidates.csv`; each candidate row includes a ten-bin stopping-time distribution (also stored in `stopping_distributions.json`). Selected-policy metrics and auxiliary harmonic-mean choices are in `selections.json`. Candidate names are unique in the CSV.

## Validation checks and run controls

Counter/reset, duplicate-prefix, same-time AND, final-step forced stop and no-earlier-than-TEASER checks are in `combination_checks.py` and its runner output. Live sequential-vs-cache replay is recorded in `sequential_replay_check.json`. The policy cache runner is `continue_validation.py`; the sequential replay checker is `sequential_replay_check.py`.

The frozen test-stage candidate settings (no test executed) are in `test_settings_frozen.json`. To resume/launch the cache-only candidate runner: `tmux new-session -d -s teaser_calimera_followup 'cd ${PROJECT_ROOT} && artifacts/TEASER_CALIMERA/run_followup.sh > artifacts/TEASER_CALIMERA/output_followup/runner.log 2>&1'`. Check with `tmux ls` and `tail -f artifacts/TEASER_CALIMERA/output_followup/runner.log`. Safe interrupt: `tmux send-keys -t teaser_calimera_followup C-c`; resume by running the launch command again. Do not use the official-test script for this validation step.
