# Corrected combined-policy validation selection

This C-split selection was performed after the official test results had already been observed and the validation implementation bug was found. It is explicitly a post-test-observation validation code correction. Only the existing validation C cache and fitted SVM/KernelRidge models were used. No test data, retraining, or cache generation was used.

The combination is experimental same-timestep AND logic, not an official method from either paper.

Target: fixed-0.90 C accuracy = 91.800%. The original grid contained 90 candidates; 85 met the target.

Primary selection: `experimental TEASER+CALIMERA same-timestep AND`, gamma=1, v=3, alpha=1; C accuracy 91.965%, mean earliness 56.388%, mean CNN forwards 5.63725, CNN MACs/sketch 834629047.

C matched-accuracy fixed control: threshold 0.902854204178, accuracy 91.965%, earliness 51.017%, mean CNN forwards 5.09955, CNN MACs/sketch 755019301.

Auxiliary maximum harmonic mean only: `COMBINED gamma=1, v=1, alpha=1`, accuracy 87.660%, earliness 41.300%, harmonic mean 0.703145. This does not replace the primary selection.

The complete 90-row table is `all_90_candidates.csv`; assertions and regression cases are recorded in `checks.json`. The former combined selection and matched threshold are preserved as invalid history in `invalidated_previous_selection.json`. The prior frozen test settings were not overwritten, and no official test was rerun.
