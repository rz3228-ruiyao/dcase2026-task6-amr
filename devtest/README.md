# Original development-test evaluation

This is the 97-prediction evaluation before adding the dual-scale refiner. The [combined study](../refiner_study/README.md) reuses all 97 predictions, adds 192 and checks every historical score. For the full comparison see [current results](../docs/RESULTS.md).

The full CASTELLA development-test split contains 1,347 queries from 566 recordings. All systems use
the original KAIST ranking G for the 14 queries with missing audio. The common-audio column excludes
those queries. Each row averages the metrics of the indicated runs. All metrics are percentages.

| ID | Proposals and ranking | Runs | R1@0.7 | R1@0.7 common audio | R10@0.7 | mAP |
|---|---|---:|---:|---:|---:|---:|
| A0 | KAIST, original G | 1 | 33.04 | 33.01 | 60.88 | 28.88 |
| A1 | KAIST, learned ranking | 12 | 39.57 | 39.61 | 62.15 | 31.18 |
| B0 | R alone, native | 3 | 32.62 | 32.58 | 56.74 | 27.83 |
| B1 | RG alone, native | 3 | 33.21 | 33.18 | 57.96 | 28.52 |
| C0 | KAIST + R, raw scores | 3 | 33.70 | 33.68 | 65.92 | 30.78 |
| C1 | KAIST + R, learned ranking | 36 | 40.36 | 40.41 | 67.36 | 31.63 |
| C2 | KAIST + RG, raw scores | 3 | 34.62 | 34.61 | 65.92 | 31.30 |
| C3 | KAIST + RG, learned ranking | 36 | 40.47 | 40.52 | 67.21 | 31.95 |

R is the additional detector without a gate. RG is the same detector design with the gate. Relative to A0, C3
improved R1@0.7 by 7.44 percentage points (95% interval 5.54 to 9.31). On the same KAIST pool,
re-ranking alone improved it by 6.53 points (A1 minus A0). The gate's incremental effect after
re-ranking was uncertain at +0.11 points (C3 minus C1, 95% interval −0.39 to 0.63).
Intervals use 5,000 paired recording-level bootstrap samples with the checkpoints held fixed.

The [evaluation driver](run.ps1) runs Check, Infer and Score as separate phases.
Check reproduced the validation outputs of 6 detectors and 84 re-rankers. Infer sealed all 97
prediction files before Score read the reference labels. Replaying these scripts requires the
original experiment workspace and frozen artifacts described by [the path definitions](protocol.py).
Checkpoints, audio and per-query outputs are external to this repository.
