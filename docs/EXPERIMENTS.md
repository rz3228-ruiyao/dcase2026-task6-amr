# Experimental design

[Project overview](../README.md) · [Results](RESULTS.md) · [Run and verify](../refiner_study/README.md) · [Archived v1 design](archive/EXPERIMENTS.md)

## Shared inputs

We use the released KAIST System 3 weights and one frozen 1 Hz encoder sequence per query.
The released decoder contributes ten intervals and the saliency branch adds a variable number.
A separate detector contributes ten intervals on 1 s windows at a 0.5 s hop. Closing the gate
keeps this detector in the system. KAIST-only controls remove it completely.

| CASTELLA split | Recordings | Queries | Role |
|---|---:|---:|---|
| Training | 824 | 2,069 | Fit the models on the shared training cohort |
| Validation | 172 | 341 | Select checkpoints and compare ablations |
| Development-test | 566 | 1,347 | Score the fixed comparisons |
| Subset with audio | 559 | 1,333 | Check the effect of the missing-audio fallback |

Recording splits are disjoint. The final two rows overlap. Every system uses the original
KAIST ranking on the same 14 queries from seven recordings without audio. The short-event
subset contains queries whose longest reference is at most 3 s. This gives 66 validation
and 366 development-test queries, of which 364 development-test queries have audio.

## Modification 1 · Fine-grained temporal localization

### 1.1 Input gating

The [gate](../detector/fine160_branch.py) computes a separate sigmoid weight for each of
seven time columns per window, conditioned on the column, the full window and the query.
The detector adds the projected weighted average to its window embedding. A zero-initialized
output projection preserves the starting representation. The paired initialization preserves
the CPU and GPU random streams.

An earlier validation study varied the hop (1 s or 0.5 s) and gate (off or on).
A fifth condition zeroed the six auxiliary re-ranking features on the ungated 0.5 s grid.
Each condition used 36 fits, for 180 total. Only the 0.5 s grid enters the joint study.

### 1.2 Boundary refinement

The [dual-scale model](../dualscale_refiner/model.py) receives seven local audio vectors per
second, about 160 ms apart, and projected text tokens. At each endpoint it considers shifts of
−2, −1, 0, +1 and +2 seconds. It compares the two sides of each possible boundary using 0.5 s
and 1.2 s half-windows. The expected legal shift is applied before clipping and rounding.

The model supervises candidates with best-reference IoU of at least 0.4. It combines
cross-entropy for valid shifts, generalized IoU loss and five times the L1 loss for normalized
center and width. It keeps the original candidate scores. The extra detector's ten intervals
stay unchanged. The [training adapter](../refiner_study/fit.py) implements the seven internal
ablations with matched seeds.

## Modification 2 · Candidate re-ranking

The [re-ranker](../reranker/train.py) samples the candidate interior, left and right edges,
and exterior from the frozen KAIST sequence. It uses text attention, source embeddings,
five interval and confidence features, and six semantic and novelty features. The soft target
for binary cross-entropy is the maximum IoU of a candidate with any reference.

For refined pools, [rebuild the affected features](../refiner_study/joint.py) and fit the
corresponding re-ranker. All merged pools use stable descending order, exact endpoint
deduplication and a maximum of ten intervals. With ranking disabled, native scores are
merged directly without calibration. The original KAIST ordering preserves duplicates.

The earlier KAIST-only study tested twelve settings with twelve seeds each (144 fits).
The alternatives covered listwise loss, removal of six features, each attention block,
interior-only pooling, M2D-CLAP alone or with memory, 1 s and 4 s edge half-widths, and each
candidate source alone. See [input construction](../reranker/kaist_ablation.py).

## Training and scoring

| Model | Epochs | Batch | AdamW learning rate | Seeds |
|---|---:|---:|---:|---:|
| Extra detector | 200 | 32 | 0.00008 | 3 |
| Boundary refiner | 15 | 8 with two accumulation steps | 0.0001 | 12 |
| Re-ranker | 20 | 32 | 0.0001 | 12 |

- Select the earliest epoch maximizing validation R1@0.7. The detector and refiner generate
  training proposals on recordings they saw during fitting. No fold-specific encoder is trained here.
- Pair refiner and ranking seeds by value. Cross these twelve seeds (2023, 42, 17, 7, 99, 123,
  11, 13, 19, 29, 31, 37) with detector seeds 2023, 42 and 17. The first detector seed informed
  the design. Average individual runs with equal weights.
- The [original evaluation](../devtest/README.md) had already reported 97 predictions.
  The [expanded protocol](../refiner_study/route_protocol.py) fixed the three configurations,
  controls and fallback rules before scoring. It added 144 predictions for the refined joint
  pools and 48 KAIST-only controls. All 289 predictions were verified before scoring together.
  All 97 historical scores matched. The development-test split has been examined previously.
- For R1 and R10 a query counts as a hit if one of the first one or ten results reaches
  IoU ≥ 0.7. The scorer computes mAP over IoU thresholds 0.50 through 0.95 in steps of 0.05.
- For paired differences, average corresponding seed differences per query, then resample
  recordings with replacement 5,000 times using seed 62026. Percentile intervals condition
  on these weights and exclude training and selection uncertainty. Comparisons are exploratory
  and have no multiple-testing correction.

## Running a single ungated control

Set DCASE_ROOT to a working data tree with the released encoder archives, the original memory_w2.0
train and validation inputs, M2D-CLAP features, and the selected detector's sealed native JSONL exports.
From the repository root in MLenv, for example, the overlapping detector with seed 2023 uses the following
commands. The cache directory is a legacy path for detector proposals. The builder reads no fold caches.

```powershell
$run = Join-Path $env:DCASE_ROOT "runs/rerank_v2"
python -B -X utf8 reranker/frozen_kaist.py --det RM2023 --cache "$run/xfit/cache" --out $run
python -B -X utf8 reranker/train.py --name KA_RM2023_s2023 --inputs KA_RM2023 --seed 2023 --pointwise --epochs 20
```

The builder checks the official archive and native proposal hashes. It also creates KA_no6_RM2023
for the paired ablation. The trainer saves raw scores before exact de-duplication. Use the same candidate
order for tied scores throughout evaluation.
