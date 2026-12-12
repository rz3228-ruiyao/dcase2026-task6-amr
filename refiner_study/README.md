# Joint localization and re-ranking study

[Results](../docs/RESULTS.md) · [Experiment design](../docs/EXPERIMENTS.md) · [Original scoring pipeline](../devtest/README.md)

This directory connects the [dual-scale model](../dualscale_refiner/model.py) to the frozen
KAIST pools, extra detectors and learned re-rankers. It uses the shared local audio and
text inputs. The [standalone three-seed study](../dualscale_refiner/README.md) has its own
cache layout and baseline.

## Inspect completed results

The repository includes [summary metrics](../docs/results/metrics.csv) and [paired
contrasts](../docs/results/contrasts.csv). Reading these two files needs no GPU or training data.

With the completed experiment workspace present, run the following **from the repository root**.
Both commands are read-only. Keep Python assertions enabled.

```powershell
python -B -X utf8 tools/export_results.py
python -B -X utf8 refiner_study/audit_routes.py
```

The first command uses the standard library to verify the local result hashes and compare both
CSVs against the aggregate results. Use `--write` only to regenerate those two tracked CSVs.
The second requires NumPy. It checks the prediction hashes, all 97 historical results,
per-query means, win counts and selected recording-level confidence intervals.
[route_tables.py](route_tables.py) separately regenerates the local Chinese discussion tables
under the workspace's `reports/` folder. It also needs the earlier paired study summaries.

## Required workspace

The training and inference scripts target Windows. Use [MLenv](../envs/MLenv.yml)
with CUDA for refinement and ranking and [dl_mid](../envs/dl_mid.yml) for the original
detectors. Scripts resolve the workspace as the **parent** of the checkout.

| Location | Contents |
|---|---|
| `DCASE_ROOT` (default `D:/DCASE2026_Task6`) | CASTELLA features, released encoder archives, original pools, manifests and data-side runs |
| `../experiments/dcase2026_task6/` | Released System 3 weights and original prediction exports |
| `../experiments/dcase2025_task1/shared/` | Shared GPU lock directory used by the training scripts |
| `../task6_seedcheck/paired_v2/` | Paired detector and ranking inputs, fitted controls, validation results and original 97 prediction files under `devtest_C/` |
| `../task6_seedcheck/refiner_v1/` | Twelve full refiners, seven sets of ablations and 48 re-trained rankers |
| `../task6_seedcheck/route_grid_v1/` | 36 additional rankers and the eight validation combinations |
| `../task6_seedcheck/route_devtest_v1/` | Fixed development-test plan, 192 new predictions, combined scores and completion receipt |

See [study.py](study.py) and [devtest/protocol.py](../devtest/protocol.py) for exact input
paths and checks. The [v1 release](../docs/archive/README.md) alone cannot reproduce this study.

## Pipeline stages

These stages describe the recorded run. Training and scoring have separate entry points.
Run new experiments in a separate workspace to preserve existing receipts.

1. **Fit the refiner.** [queue_study.py](queue_study.py) starts the validation study.
   [fit.py](fit.py) reconstructs the frozen 256-dimensional text projection. Of the local
   audio grids it uses the unshifted one, with seven token centers per second. Column j
   in second k is centered at `k + min((j + 0.5) * 0.16, 0.98)` seconds, including padding
   in the last column. Training uses the 2,069 shared queries and 341 validation queries.
2. **Verify controls and re-train rankers.** Once the first plan exists, run
   [seal_joint.py](seal_joint.py) in the same environment. It verifies the original
   controls and writes `joint_ready.json` for the waiting queue. [joint.py](joint.py)
   compares keeping old scores, recomputing them with the frozen ranker, and retraining.
   The seven internal refiner ablations follow. [recover_analysis.py](recover_analysis.py)
   can finish interrupted analysis from the saved predictions in a fresh CPU process.
3. **Complete the validation grid.** [complete_grid.py](complete_grid.py) trains the
   ungated, refined combinations. Before it dispatches [grid_metrics.py](grid_metrics.py),
   it checks `analysis_ready.json` in the grid directory. The receipt records the SHA-256
   digests of the training plan and reviewed analysis script under `plan` and `code`.
   With the training receipt already in place, the standalone CPU analysis can recover an
   interrupted aggregation without retraining.
4. **Freeze and replay.** [route_protocol.py](route_protocol.py) fixes the comparisons.
   [route_infer.py](route_infer.py) verifies 108 weights, replays validation, rebuilds the
   changed features, and seals all predictions. The input adapter discards cached targets
   and uses dummy targets for collation.
5. **Score.** [route_score.py](route_score.py) verifies all 289 predictions before reading
   development-test labels. CPU workers reuse the [original scorer](../devtest/score.py).
   All 97 historical measurements must match, including the common-audio subset.

Each run writes progress to `events.jsonl` and `status.json`. Check `COMPLETE.json` and its
hashes before consuming results. Study scripts use a shared GPU lock and check for
`STOP_REQUESTED`. A completed directory should stay intact. Several receipts depend
on the exact bytes of source files, including line endings.
