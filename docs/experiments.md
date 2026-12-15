# Experiments in the final report

[Retrieval and IoU](figures/1_retrieval.png) · [System overview](figures/2_overview.png) · [Gating](figures/3_gating.png) · [Refinement](figures/4_refinement.png) · [Reranking](figures/5_reranking.png) · [Results](results/single_detector/README.md)

## Settings

| Module | Epochs | Batch | AdamW learning rate | Seeds |
|---|---:|---:|---:|---:|
| Retrained detector | 200 | 32 | 0.00008 | 3 |
| Boundary refinement | 15 | 8, accumulate 2 batches | 0.0001 | 12 |
| Reranking | 20 | 32 | 0.0001 | 12 |

Detector seeds are 2023, 42 and 17. The downstream seeds are 2023, 42, 17, 7, 99, 123, 11, 13, 19, 29, 31 and 37. Each stage keeps the earliest epoch with the best validation first-hit count. The released KAIST checkpoint uses seed 2023.

## What changes in each comparison

- **Feature gating.** The detector reads one-second windows with a 1 s or 0.5 s hop. At either hop, `--gating` adds a query-conditioned residual from seven M2D columns before cross-attention. Compare with the same hop and seed with gating off.
- **Boundary refinement.** Each endpoint considers shifts of −2, −1, 0, 1 and 2 seconds. A scaled dot product between the candidate query and each boundary key, plus a learned shift bias, gives each logit. The two half-widths are 0.5 and 1.2 s. Use `--arm full`, `narrow`, `wide` or `repeated`. The last repeats a 1 Hz vector at the seven local positions. Run the full model first for each seed to check matched initialization.
- **Reranking.** Sample the interior, both edges and the outside context from frozen KAIST memory. Outside samples start beyond the edge regions and extend up to 10 s on each side. Drop sample points beyond the recording. Compare `--width 1`, `2` and `4` in seconds. At width 2, `--ablation inside` masks both edge vectors and the exterior vector while retaining the six additional features. `--ablation zero6` zeros those features and keeps all four regions. Train each setting separately.

Each system takes candidate intervals from one detector, with ten decoder slots and up to ten saliency intervals. The eight combinations cross two detector choices with refinement on/off and reranking on/off. Refinement alone preserves the ranking. For both stages together, use the same seed, move endpoints first, recompute all region features and IoU targets, then train a new reranking model. Learned rankings remove exact duplicate intervals before returning up to ten results.

The selected combination uses KAIST, refinement and reranking. The development-test comparison reuses earlier baseline predictions. It includes every query, with unchanged KAIST results where local audio is unavailable.

## External inputs and entry points

Run commands from the repository root. Table verification only needs NumPy. Model work uses Python 3.11, PyTorch, NumPy, SciPy, scikit-learn, PyYAML and tqdm. The original training path uses CUDA, including Triton for the optimized detector scan. Feature extraction also needs librosa, Transformers, the M2D-CLAP environment and pretrained weights. See [KAIST](../upstream/kaist/README.md) for the upstream model.

Set `DCASE_ROOT` to the external data directory and `KAIST_CHECKPOINT` to the released System 3 checkpoint. The YAML prefix `DATA/` resolves to this root. The code expects CASTELLA release JSONL files in `manifests/official_35fcbaf`, external M2D audio in `assets/nthu_staging/castella/M2D_audio` and local features in `assets/castella`. Clotho-Moment pretraining also needs its release manifests and feature files. The original data, run archives, pretrained weights and per-query predictions are not distributed here.

1. [Feature preparation](../features/prepare.py), [text and audio extraction](../features/extract.py), [batched audio extraction](../features/bulk_audio.py) and [fine features](../features/fine_extract.py) build the local feature trees. [Test preprocessing](../features/test_features.py) handles additional recordings cropped to their annotated durations.
2. [Released KAIST export](../runner/kaist.py) writes `candidates.json` and the frozen memory index for each split. For detector training use [train_detector.py](../runner/train_detector.py) with `--exp P1` for Clotho-Moment, then `--exp G1` or `--exp G2R` for the 1 s or 0.5 s hop, respectively. Supply the pretraining checkpoint with `--parent`. Use `--allow-partial` for the common CASTELLA recordings and `--eval-microbatch 16`. [Candidate export](../runner/candidates.py) reads the selected retrained detector.
3. [pipeline.py](../pipeline.py) builds a split for one detector. Run it on train and validation with the same output directory. Supply `--memory` for reranking and `--refiner` to move the endpoints. Use a different output directory per setting and seed.
4. [Refinement training](../dualscale_refiner/fit.py) and [reranking training](../reranker/train.py) read the resulting `train.pt` and `val.pt`. Apply a selected reranking checkpoint with `--reranker`. [Scoring](../tools/score.py) checks the expected query count before evaluating the exported JSONL file.

For example, with both KAIST exports already available in `runs/kaist/{train,val}`, the selected combination for seed 2023 uses the following commands.

```sh
python pipeline.py runs/kaist/train/candidates.json train runs/base
python pipeline.py runs/kaist/val/candidates.json val runs/base
python -m dualscale_refiner.fit runs/base runs/refine --seed 2023
python pipeline.py runs/kaist/train/candidates.json train runs/moved --refiner runs/refine/models/full_s2023/best.pth --memory runs/kaist/train
python pipeline.py runs/kaist/val/candidates.json val runs/moved --refiner runs/refine/models/full_s2023/best.pth --memory runs/kaist/val
python -m reranker.train runs/moved runs/rank --seed 2023
python pipeline.py runs/kaist/val/candidates.json val runs/output --refiner runs/refine/models/full_s2023/best.pth --memory runs/kaist/val --reranker runs/rank/best.pth
python tools/score.py runs/output/val_predictions.jsonl /path/to/castella_val_release.jsonl --expected 341
```
