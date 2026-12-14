# Single-detector report evidence

[Project overview](../../../README.md) · [System scores](summary.csv) · [Run scores](runs.csv) · [Paired gains](contrasts.csv)

The [DCASE Task 6 primary metric](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio)
is the percentage of queries with a first-ranked interval at IoU ≥ 0.7 against any reference.
The 341 validation queries come from 172 recordings. Each detector contributes both its own
decoder intervals and its own saliency intervals. The two detectors never run together in this study.

## Validation selection

KAIST means KAIST System 3 + Saliency Reuse using the released checkpoint with seed 2023.
Gate denotes the independently trained 0.5 s hop model with input gating. Its difference from
KAIST includes retraining and a change in hop. The fixed-hop contrasts in [contrasts.csv](contrasts.csv)
isolate the gate more closely. The complete reranker uses a 2 s boundary half-width.

| Detector | Refine | Rerank | Seeds | R1 | R10 | mAP |
|---|---|---|---|---:|---:|---:|
| KAIST | No | No | 1 | 34.60 | 67.74 | 31.42 |
| Gate | No | No | 3 | 41.45 | 65.10 | 35.04 |
| KAIST | Yes | No | 12 | 38.64 | 68.60 | 34.31 |
| KAIST | No | Yes | 12 | 47.17 | 68.21 | 36.43 |
| Gate | Yes | No | 3 × 12 | 43.96 | 66.18 | 37.18 |
| Gate | No | Yes | 3 × 12 | 45.62 | 65.14 | 36.42 |
| **KAIST** | **Yes** | **Yes** | **12** | **47.39** | **69.43** | **38.41** |
| Gate | Yes | Yes | 3 × 12 | 47.03 | 67.14 | 38.83 |

We ranked the eight systems by mean validation R1 before rounding. Ties favor fewer changes,
then KAIST proposals. Each gated checkpoint is paired with the same 12 downstream seeds.
The refiner and reranker share a seed within a pair. Each row averages runs with equal weight.
Refinement preserves the original order when used alone. With both modules we refine first,
recompute features and overlap targets, then train a new reranker. Learned rankings remove
duplicate intervals before taking the top ten. Original rankings retain duplicates.

The last comparison reused previously evaluated development-test predictions for KAIST
and the validation winner. Across 1,347 queries the gain was +7.44 points [5.40, 9.44].
Fourteen queries used the same fallback predictions. Excluding them gave +7.52 points.
The [earlier experiments](../../RESULTS.md) use different candidate pools.

## Reproduce the six CSV files

From the repository root, use Python 3.11 and NumPy. The first command checks the tracked
files without writing. The second generates a separate copy.

```sh
python tools/report_tables.py --check
python tools/report_tables.py --out runs/report-replay
```

| Report section | Archive | What to check |
|---|---|---|
| Dataset | [Cohorts](cohorts.csv) | Queries, split exclusions, multi-interval queries and duration per distinct recording |
| Detector selection | [Checkpoints](detector_checkpoints.csv) | Three matched seeds per setting, selected epochs, weight and prediction digests |
| Parameter comparisons and eight systems | [Runs](runs.csv) and [means](summary.csv) | R1, R10, mAP, coverage, conditional R1 and paired seeds |
| Uncertainty and ablations | [Contrasts](contrasts.csv) | System minus reference in percentage points, calculated before rounding |
| Interpretation | [Discussion](discussion.csv) | Mean query counts, recovered and lost hits, near misses and rank changes |

The two gated settings in the detector sweep use the same fine-feature branch. At both hops,
selection kept the earliest checkpoint with maximum decoder validation R1 over 200 epochs.
We then scored decoder and saliency proposals jointly. The released baseline has no project
selection epoch. Its blank fields in the checkpoint table are intentional. The six downstream
controls include three refinement variants, 1 s and 4 s reranker widths, and an ablation
masking both boundary regions and the exterior while retaining the six scalar audio features.

[The evidence file](evidence.json) contains binary indicators in a common query order within
each split. Recording indices are anonymous. `first`, `top10` and `covered` indicate a match
at rank one, in the top ten or anywhere in the pool. `same_winner` compares the winning
proposal index across matched rerankers before and after refinement. Conditional R1 is
100 times total first hits divided by total covered queries across runs. Short queries
have no reference longer than 3 s. A recovered near miss had initial IoU in [0.5, 0.7).

The evaluator rounds each run's mAP to two decimals. We store those per-run scores and
average them before display. Recomputing AP itself requires the scored intervals and
reference labels. For intervals on R1 gains, we average the paired hit difference for
each query and resample recordings 5,000 times with NumPy seed 62026. Each draw retains
all queries from a sampled recording. These intervals condition on the fitted models.
They do not measure uncertainty from repeating model selection or retraining the baseline.

## Rebuild the evidence from the experiment archives

The optional export requires the existing local experiment tree, the released checkpoint,
the [CASTELLA](https://arxiv.org/abs/2511.15131) manifests and audio, NumPy and scikit-learn.
No GPU is required. Set the three paths to the corresponding local inputs.

```sh
python tools/report_evidence.py --archive /path/to/task6_seedcheck --data /path/to/DCASE2026_Task6 --released /path/to/system3_seed2023.pth --out runs/report-replay/evidence.json
python tools/report_tables.py --input runs/report-replay/evidence.json --check
```

The exporter reads the original and replicated detector archives under
`runs/rerank_v2/xfit` and `paired_v2/runs/rerank_v2/xfit`. It verifies selected checkpoint
and prediction hashes, takes decoder endpoints from the duration-capped native export and
full-precision confidences and saliency intervals from the same epoch. It checks the released
and selected gated models against stored per-query results. It reads the remaining outcomes
from `paired_v2`, `refiner_v1` and `dualpool_v1` and verifies the final scoring receipt.
The script uses archived development-test results without running a new selection or scoring job.
