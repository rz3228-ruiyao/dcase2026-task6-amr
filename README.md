# DCASE 2026 Task 6 · Audio Moment Retrieval

CS-GY 6933 Machine Listening · Xiaoyi Xu, Ruiyao Zhang, Haosen Sun, Haoyu Chen

Given a 1–5 minute recording and a text query, return up to ten ranked time intervals.
**R1@0.7** is the percentage of queries for which the first interval overlaps at least one reference
with temporal intersection over union of 0.7 or higher.

[Results and ablations](docs/RESULTS.md) · [Experimental design](docs/EXPERIMENTS.md) · [Run and verify](refiner_study/README.md) · [Earlier experiments](docs/archive/README.md)

## Current pipeline

**Modification 1 improves temporal localization.** It uses the same fine audio resolution at two
different points. **Modification 2 ranks the resulting candidates.** We evaluated all eight
combinations of the three switches.

| Component | What changes | Implementation |
|---|---|---|
| 1.1 Input gating | An extra detector weights seven audio features per 1 s window using the text query. Its 0.5 s hop and ten output slots stay fixed. | [Gate](detector/fine160_branch.py) · [Detector](detector/train_f160.py) |
| 1.2 Boundary refinement | Two local windows compare the audio inside and outside each KAIST boundary. This step only moves KAIST decoder and saliency intervals. | [Model](dualscale_refiner/model.py) · [Paired training](refiner_study/fit.py) |
| 2 Candidate re-ranking | A shared model uses the frozen KAIST encoder and four regions per interval. It learns to predict overlap and ranks the merged pool. | [Pool builder](reranker/frozen_kaist.py) · [Re-ranker](reranker/train.py) |

```text
Frozen KAIST System 3 ──► 1.2 Refine KAIST boundaries ──┐
                                                        ├─► 2 Re-rank ─► Deduplicate ─► Top 10
Extra detector with 1.1 input gating ──► 10 intervals ──┘
```

## Three predeclared comparisons

Each configuration combines KAIST with the extra detector and uses a matched re-ranker.
Each row averages 36 runs from three detector seeds and twelve paired ranking seeds.
Scores are percentages on CASTELLA. The development-test split contains 1,347 queries.

| Configuration | Validation R1@0.7 | Dev-test R1@0.7 | Dev-test R10@0.7 | Dev-test mAP |
|---|---:|---:|---:|---:|
| Gate + re-ranking | 48.22 | 40.47 | 67.21 | 31.95 |
| Refinement + re-ranking | 49.05 | 41.22 | 68.30 | 32.92 |
| Gate + refinement + re-ranking | 48.82 | 41.24 | 68.33 | 33.14 |

Re-ranking produced the largest gain. With both localization steps enabled, it added **6.06 percentage
points** on development-test. Adding refinement to the gated, re-ranked system added **0.76 points**
(95% interval 0.09 to 1.45). Adding the gate to the refined, re-ranked system added **0.02 points**
(−0.45 to 0.52). The [paired comparisons](docs/RESULTS.md#paired-comparisons) explain the uncertainty.

## Where to start

| Goal | Start here |
|---|---|
| Inspect the results without data or a GPU | [All eight combinations](docs/RESULTS.md) · [Metrics CSV](docs/results/metrics.csv) · [Paired changes CSV](docs/results/contrasts.csv) |
| Understand the split, training and selection rules | [Experimental design](docs/EXPERIMENTS.md) |
| Audit an existing joint experiment | [Study scripts and workspace layout](refiner_study/README.md) |
| Inspect the original 97 development-test predictions and protocol | [Original evaluation summary](devtest/README.md) |
| Explore the standalone three-seed refiner | [Standalone implementation and separate results](dualscale_refiner/README.md) |
| Find the earlier detector studies, cross-fitted models or v1 data release | [Archive](docs/archive/README.md) |

### Source layout

- [features](features/) extracts audio and text features. [detector](detector/), [kaist_recipe](kaist_recipe/) and [runner](runner/) train and export the additional detectors.
- [dualscale_refiner](dualscale_refiner/) defines the boundary model. [reranker](reranker/) builds and ranks candidate pools. [refiner_study](refiner_study/) connects the two under the shared evaluation protocol.
- [devtest](devtest/) holds the original evaluation stages. [evaluation](evaluation/) contains metric helpers. [upstream/kaist](upstream/kaist/) contains the released KAIST source and license.
- [envs](envs/) stores the training environments. [tools](tools/) includes the v1 release checks. [fine_160ms](fine_160ms/) contains earlier feature experiments.

The repository includes code and aggregate scores. Replaying the study requires external audio
features, weights, candidate archives and experiment receipts. The v1 data release covers the older pipeline only.
