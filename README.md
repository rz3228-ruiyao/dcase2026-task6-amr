# DCASE 2026 Task 6 · Audio Moment Retrieval

CS-GY 6933 Machine Listening · Xiaoyi Xu, Ruiyao Zhang, Haosen Sun, Haoyu Chen

Given a 1–5 minute recording and a text query, return up to ten ranked time intervals.
**R1@0.7** is the percentage of queries for which the first interval overlaps at least one reference
with temporal intersection over union of 0.7 or higher.

[Final report results and reproduction](docs/results/single_detector/README.md) · [Validation and test metrics](docs/results/single_detector/summary.csv) · [Paired comparisons](docs/results/single_detector/contrasts.csv)

## Final single-detector study

**KAIST** denotes the released KAIST System 3 checkpoint (seed 2023) with saliency reuse. Each
experiment uses one detector. Its ten decoder slots and up to ten saliency intervals share one
candidate pool. Switching to the gated detector replaces both sources together.

| Component | What changes | Implementation |
|---|---|---|
| Feature gating | Weight seven fine audio features per second using the query and window context. Test 1 s and 0.5 s hops. | [Gate](detector/fine160_branch.py) · [Detector](detector/train_f160.py) |
| Boundary refinement | Use 0.5 s and 1.2 s of context on each side to adjust intervals from either source. | [Model](dualscale_refiner/model.py) · [Paired training](refiner_study/fit.py) |
| Reranking | Score each candidate from its current interval, text and acoustic context. Recompute features and retrain the reranker after refinement. | [Features](reranker/xin.py) · [Reranker](reranker/train.py) |

We selected **KAIST → refinement → reranking** because it had the highest mean validation
R1 among eight combinations. Using all three components gave the highest validation mAP
(38.83%). Scores below are percentages. The 12 runs use the same detector and paired downstream seeds.

| System | Runs | Validation R1 | Development-test R1 | Development-test R10 | Development-test mAP |
|---|---:|---:|---:|---:|---:|
| KAIST | 1 | 34.60 | 33.04 | 60.88 | 28.88 |
| KAIST with refinement then reranking | 12 | 47.39 | 40.48 | 63.65 | 32.82 |

The gain was **7.44 percentage points** (95% recording bootstrap interval +5.40 to +9.44).
We rescored archived development-test predictions previously evaluated during exploration.
Run `python tools/report_tables.py --check` with NumPy to verify the six CSV files locally.

## Earlier two-detector study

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
| Rebuild the final report tables without audio or a GPU | [Single-detector study](docs/results/single_detector/README.md) · [Per-run scores](docs/results/single_detector/runs.csv) |
| Inspect the earlier two-detector results | [Results](docs/RESULTS.md) · [Metrics](docs/results/metrics.csv) · [Paired changes](docs/results/contrasts.csv) |
| Understand the earlier two-detector design | [Experimental design](docs/EXPERIMENTS.md) |
| Audit an existing joint experiment | [Study scripts and workspace layout](refiner_study/README.md) |
| Inspect the original 97 development-test predictions and protocol | [Original evaluation summary](devtest/README.md) |
| Explore the standalone three-seed refiner | [Standalone implementation and separate results](dualscale_refiner/README.md) |
| Find the earlier detector studies, cross-fitted models or v1 data release | [Archive](docs/archive/README.md) |

### Source layout

- [features](features/) extracts audio and text features. [detector](detector/), [kaist_recipe](kaist_recipe/) and [runner](runner/) train and export the additional detectors.
- [dualscale_refiner](dualscale_refiner/) defines the boundary model. [reranker](reranker/) builds and ranks candidate pools. [refiner_study](refiner_study/) connects the two under the shared evaluation protocol.
- [devtest](devtest/) holds the original evaluation stages. [evaluation](evaluation/) contains metric helpers. [upstream/kaist](upstream/kaist/) contains the released KAIST source and license.
- [envs](envs/) stores the training environments. [tools](tools/) includes the v1 release checks. [fine_160ms](fine_160ms/) contains earlier feature experiments.

The repository includes code, anonymized outcomes and aggregate scores. Replaying the study requires external audio
features, weights, candidate archives and experiment receipts. The v1 data release covers the older pipeline only.
