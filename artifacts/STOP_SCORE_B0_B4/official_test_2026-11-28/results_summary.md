# Frozen ResNet-18 B0–B4 official test evaluation

- Frozen settings SHA256: `b2bee8867b1adb995a11ab51eadcc064f8f4f34de494cfd880d948c49c2dbbfe`
- 50,000 official test sketches; 2,500 per class.
- Exploratory limitation: this test set was previously examined in TEASER/CALIMERA analysis.
- Batch-1 online latency: not measured.
- Test results did not change any model, seed, or threshold.

## Policy results

| Policy | Accuracy | Mean earliness | Harmful gap | Mean CNN forwards | CNN MACs | Head Linear MACs |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.9328 | 0.5510 | 0.0264 | 5.508 | 40777156978688 | 0 |
| B1/seed0 | 0.9338 | 0.5331 | 0.0269 | 5.329 | 39452647430144 | 6175013376 |
| B1/seed1 | 0.9345 | 0.5376 | 0.0261 | 5.374 | 39785329405952 | 6227071872 |
| B1/seed2 | 0.9345 | 0.5355 | 0.0260 | 5.354 | 39635200557056 | 6203556352 |
| B2/seed0 | 0.9351 | 0.5319 | 0.0259 | 5.318 | 39367959361536 | 6536085504 |
| B2/seed1 | 0.9354 | 0.5353 | 0.0249 | 5.351 | 39615657156608 | 6577274880 |
| B2/seed2 | 0.9349 | 0.5326 | 0.0256 | 5.325 | 39416965918720 | 6544318464 |
| B3/seed0 | 0.9339 | 0.5343 | 0.0264 | 5.342 | 39542517460992 | 6188891008 |
| B3/seed1 | 0.9336 | 0.5337 | 0.0268 | 5.336 | 39502542323712 | 6182705152 |
| B3/seed2 | 0.9341 | 0.5361 | 0.0259 | 5.360 | 39680209600512 | 6210506752 |
| B4/seed0 | 0.9343 | 0.5292 | 0.0261 | 5.291 | 39170008403968 | 6503104512 |
| B4/seed1 | 0.9347 | 0.5321 | 0.0257 | 5.320 | 39383209136128 | 6538469376 |
| B4/seed2 | 0.9348 | 0.5324 | 0.0258 | 5.323 | 39403344760832 | 6541787136 |
| fixed_090 | 0.9194 | 0.5065 | 0.0380 | 5.063 | 37480688713728 | 0 |

B1–B4 mean and sample SD across the three head seeds are in `metrics.json`. Paired bootstrap intervals sample the same test IDs and do not include training-seed variability. Calibration audits and test empirical risk are stored separately in `agc_audit.json`. Fixed-0.90 baseline comparison: {"path": "artifacts/TEASER_CALIMERA/official_test_2026-11-25_latency_corrected/fixed_090_per_sketch.csv", "matched": true, "rows": 50000, "mismatch_count": 0, "first_mismatch_ids": []}.

CNN MACs count Conv2d and Linear multiply-accumulates for a 64×64 forward, one MAC reported as one FLOP. Prefix CNN outputs are reused when observed point counts repeat; feature construction and head decisions occur at every nominal step. Head MACs count Linear multiply-accumulates at each nominal head call. Rasterization, normalization, softmax, sorting, entropy, history feature construction, activations, biases, residual additions, pooling, BN, AGC comparisons, transfers and I/O are excluded.
