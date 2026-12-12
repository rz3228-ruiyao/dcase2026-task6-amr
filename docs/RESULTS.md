# CASTELLA results and ablations

[Overview](../README.md) · [Protocol](EXPERIMENTS.md) · [All metrics](results/metrics.csv) · [Paired differences](results/contrasts.csv) · [Earlier v1 results](archive/RESULTS.md)

Re-ranking gave the largest improvement in top-1 recall. Refinement added a smaller gain
after re-ranking. The gate's incremental effect was uncertain. The three configurations
were specified before scoring, so all three are reported.

## Eight combinations

All eight rows use the frozen KAIST proposals and an additional detector. The first row
merges their uncalibrated scores. Each subsequent row names the operations enabled.
Validation covers 341 queries. The development-test set contains 1,347 queries,
including 14 with a shared KAIST fallback. All metrics below are percentages.

| Enabled operations | Runs | Validation R1@0.7 | Dev-test R1@0.7 | Dev-test R10@0.7 | Dev-test mAP |
|---|---:|---:|---:|---:|---:|
| Raw scores | 3 | 39.69 | 33.70 | 65.92 | 30.78 |
| Gate | 3 | 39.00 | 34.62 | 65.92 | 31.30 |
| Refinement | 36 | 41.54 | 34.30 | 66.71 | 31.69 |
| Gate + refinement | 36 | 41.11 | 35.18 | 67.03 | 32.20 |
| Re-ranking | 36 | 48.48 | 40.36 | 67.36 | 31.63 |
| Gate + re-ranking | 36 | 48.22 | 40.47 | 67.21 | 31.95 |
| Refinement + re-ranking | 36 | 49.05 | 41.22 | 68.30 | 32.92 |
| Gate + refinement + re-ranking | 36 | 48.82 | 41.24 | 68.33 | 33.14 |

Each of the last three rows averages three detector seeds crossed with twelve paired
refiner or re-ranker seeds. Runs without refinement or re-ranking have only three distinct
outputs. The full study covers 222 joint runs and 67 controls.

## Paired comparisons

The table reports development-test R1@0.7 changes in percentage points. Compute differences
before rounding. Intervals resample recordings 5,000 times and condition on the selected
checkpoints. No multiple-comparison correction was applied.

| Change | Held fixed | Change in points | 95% interval |
|---|---|---:|---:|
| 1. Add gating and refinement together | Learned ranking | +0.87 | [0.12, 1.66] |
| 1.1 Add gating | Learned ranking | +0.11 | [−0.39, 0.63] |
| 1.1 Add gating | Refinement and learned ranking | +0.02 | [−0.45, 0.52] |
| 1.2 Add refinement | Learned ranking | +0.85 | [0.23, 1.46] |
| 1.2 Add refinement | Gating and learned ranking | +0.76 | [0.09, 1.45] |
| 2. Add re-ranking | Both localization steps disabled | +6.66 | [5.06, 8.27] |
| 2. Add re-ranking | Both localization steps enabled | +6.06 | [4.35, 7.80] |
| Replace the gate with refinement | Learned ranking | +0.74 | [−0.02, 1.51] |

**Adding and replacing answer different questions.** Adding refinement to the gated system
raised top-1 recall by 0.76 points. Replacing the gate with refinement gave a similar mean
change, but its interval includes zero. With re-ranking enabled, the gate-by-refinement
interaction was −0.09 points [−0.47, 0.30].

On queries whose longest reference was at most 3 s, adding refinement to the gated,
re-ranked system gave +3.75 points on validation (66 queries) and +1.22 points on
development-test (366 queries, interval −0.47 to 2.78). This subgroup analysis is exploratory.

## KAIST and detector controls

The first six rows use only KAIST candidates. The last two use only the extra detector on
available audio. Every row includes the same fallback on the full development-test split.

| Configuration | Runs | Dev-test R1@0.7 | Dev-test R10@0.7 | Dev-test mAP |
|---|---:|---:|---:|---:|
| KAIST original | 1 | 33.04 | 60.88 | 28.88 |
| KAIST refine in original order | 12 | 35.50 | 62.27 | 30.41 |
| KAIST re-rank | 12 | 39.57 | 62.15 | 31.18 |
| KAIST refine keeping learned scores | 12 | 40.49 | 63.78 | 32.94 |
| KAIST refine and rescore with frozen ranker | 12 | 40.53 | 63.88 | 32.84 |
| KAIST refine and retrain ranker | 12 | 40.48 | 63.65 | 32.82 |
| Extra detector alone | 3 | 32.62 | 56.74 | 27.83 |
| Gated extra detector alone | 3 | 33.21 | 57.96 | 28.52 |

The full system gained 8.20 points over the original KAIST ranking. That comparison also
changes candidate sources. Adding the ungated detector to the KAIST re-ranker without
refinement accounted for +0.79 points [0.09, 1.52] in its own controlled comparison.

## Internal ablations on validation

Each refiner variant uses twelve matched seeds, the original KAIST ordering and no extra
detector. The complete refiner scored 38.64%. Removing text guidance caused the largest drop.

| Refiner variant | R1@0.7 | Change from complete model in points |
|---|---:|---:|
| Narrow window only | 37.39 | −1.25 |
| Wide window only | 38.22 | −0.42 |
| No explicit contrasts | 37.29 | −1.34 |
| No text attention output | 36.51 | −2.13 |
| Repeated 1 Hz features | 37.29 | −1.34 |
| Regression only | 38.25 | −0.39 |
| Cross-entropy only | 38.59 | −0.05 |

The KAIST-only re-ranker scored 47.17%. Keeping decoder candidates alone gave 42.69%,
and keeping saliency candidates alone gave 40.71%. In the separate detector study,
gating changed validation top-1 recall after re-ranking by −0.24 points on the 1 s grid
and −0.25 points on the 0.5 s grid. See the [validation design](EXPERIMENTS.md).

## Data and provenance

- [Metrics CSV](results/metrics.csv) covers all eight combinations, controls and the seven
  refiner ablations. Recall and mAP are percentages. Mean IoU is on a 0–1 scale.
- [Contrasts CSV](results/contrasts.csv) reports configuration minus reference in percentage
  points, with paired 95% intervals. The audio subset contains 1,333 queries.
- [Study scripts](../refiner_study/README.md) explain how to check the CSVs against local
  results. The [original evaluation](../devtest/README.md) supplied 97 previously scored
  predictions. The joint evaluation reproduced all 97 and added 192.
- The [standalone refiner](../dualscale_refiner/README.md) used three seeds and a separate
  feature cache. Its original baseline differs. Keep its numbers within that comparison.
