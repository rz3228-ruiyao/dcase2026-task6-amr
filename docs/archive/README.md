# Archived v1 experiments

[Current project](../../README.md) · [Current results](../RESULTS.md) · [Archived design](EXPERIMENTS.md) · [Archived results](RESULTS.md)

All commands below assume the repository root unless a different directory is specified. The Drive archives describe v1 and omit artifacts needed by the later paired runs.

The v1 pipeline, figures and scores below describe earlier experiments. They do not establish the effects
of any component in the current frozen-memory study. Earlier gated detector runs reset the CUDA seed
during branch initialization, so their seed comparisons are superseded.


We start from **KAIST System 3** (frozen released weights; M2D-CLAP features, text-to-audio cross-attention, BiMamba
encoder, DETR slots with cascade refinement, plus saliency proposals) and change two things:

1. **Input side — several detectors.** Besides KAIST's own candidates (10 refined DETR slots = "orange",
   about 4 saliency proposals = "green"), the candidate pool gets 10 intervals from a BiMamba detector we trained with
   the KAIST recipe on *overlapping* audio windows (1 s windows, 0.5 s hop). The window was chosen by a step-wise study
   over six windows (0.5 s to 4 s); a 2-second-window detector, part of the earlier final system RRM, added nothing
   measurable and was removed. The re-ranker also reads the encoder memory of two detector families (KAIST-recipe
   fold models and overlapping-window fold models).
2. **Re-ranker.** A small learned model scores every candidate of the pool (about 24 per query) from the audio around
   it, the text, and a few per-candidate numbers, and replaces KAIST's own ordering.

The proposal's second idea — 160 ms fine-grained audio tokens for sharper boundaries — did not help the system. It was
tried first on the KAIST detector, then re-tested on our own detectors with the final system's training command
(non-overlapping and overlapping windows): the overlapping-window detector itself got better (first hits 147 vs 132–137
over three seeds of the plain detector), but the full system did not (+0.67 / +0.92 first hits, not measurable). See
[docs/RESULTS.md](RESULTS.md#160-ms-fine-features).

Results, ablations and the exact experimental protocol: [docs/RESULTS.md](RESULTS.md) and
[docs/EXPERIMENTS.md](EXPERIMENTS.md).

## Pipeline

```
                     ┌─ KAIST System 3 (frozen) ──── 10 orange (refined DETR slots) + ~4 green (saliency) ─┐
 audio ─ M2D-CLAP ───┤                                                                                     ├─ pool (~24)
 text  ─ M2D-CLAP ───┘─ overlapping-window BiMamba detector (1 s / 0.5 s hop) ─── 10 candidates ──────────┘     │
                                                                                                                 ▼
   for every candidate:  4 segments (inside / left edge / right edge / outside) read from two cross-fitted
                         encoder memories (KAIST-recipe folds, overlapping-window folds) = 8 × 256-d vectors,
                         + text tokens (cross-attention), + 5 box/score numbers + 6 CLAP/novelty numbers
                                                                                                                 ▼
   re-ranker: per-segment projection → text cross-attention → candidate MLP (+ source embedding)
              → self-attention across candidates → one score per candidate (trained to regress IoU)
                                                                                                                 ▼
   exact de-duplication of identical intervals → top-10 output
```

Figures (made by `tools/make_figures.py`): [system overview](../figures/fig1_overview.png),
[re-ranker](../figures/fig3_reranker.png), and the [160 ms branch](../figures/fig2_branch.png) that was tested but is
not in the final system.

## Repository layout

| Folder | What it contains |
|---|---|
| `reranker/` | Candidate pools, cross-fitted memories, the re-ranker, ablations, evaluation. Start at `bm_queue.py`. |
| `detector/` | Training and export of our BiMamba detectors with the KAIST recipe (`train_v.py`, `cache_v.py`, `xfit_cache.py`); the 160 ms branch for them (`fine160_branch.py`, `train_f160.py`, `cache_f160.py`). |
| `kaist_recipe/`, `runner/` | Training loop, data handling and fusion code shared by the detectors (our re-implementation of the KAIST recipe). |
| `features/` | M2D-CLAP feature extraction from the CASTELLA waveforms (1 s, overlapping and 2 s windows; `win_extract.py` for the window study; `fine_extract.py` for the 160 ms columns). |
| `fine_160ms/` | The 160 ms fine-feature experiments (fine-token extraction, gated fine-token input, probes). |
| `evaluation/` | Metrics and validation scoring helpers. |
| `upstream/kaist/` | KAIST System 3 source (MIT licence, see `upstream/kaist/LICENSE`); weights and data are not included. |
| `docs/` | Results, experimental design, architecture figures, and `file_map.json` (the initial source snapshot). |

Main files of the final system:

| Step | Script |
|---|---|
| KAIST candidates, saliency proposals on the training split | `reranker/build.py`, `reranker/green_train.py`, `reranker/pool3.py` |
| Our detectors' candidates in the pool | `reranker/bm_pool.py` (uses `reranker/swap.py`) |
| 6 per-candidate CLAP / novelty numbers | `reranker/xin.py sem` |
| Cross-fitted memories (4 folds per family) | `reranker/gmemb.py`, `reranker/gmem.py`, `reranker/mmerge.py`; folds from `reranker/xfit_queue.py` |
| Re-ranker training | `reranker/train.py` (model, loss), `reranker/train_xm.py` (validation averaged over the 4 fold memories) |
| Exact de-duplication | `reranker/final_dedup.py` |
| Final system's input (RRM's input without the 2-second-window detector) | `reranker/bm_ablate.py d3` → `pool3Msemkrmxm_d3` |
| Ablations and their analysis | `reranker/bm_ablate.py`, `reranker/bm_queue.py`, `reranker/bm_check.py` |
| Detector-window study | `features/win_extract.py` (new window grids), `reranker/win_pool.py` (superset pool, subset arms), `reranker/win_queue.py` (detectors, forward selection → `analysis/win.json`), `reranker/par_run.py` (four runs at a time) |
| Checks on the final system | `reranker/final_ablate.py` (ablation inputs), `reranker/curve_xm.py` (per-epoch hits), `reranker/seed_pool.py` (detector-seed and cross-fitted-candidate pool), `reranker/audit_queue.py` (→ `analysis/audit1.json`, `analysis/audit2.json`) |
| Outside range and the proposal's hyper-parameters, re-run on the final system | `reranker/outer_hp.py` + `reranker/outer_queue.py` (→ `analysis/outer.json`), `reranker/hp_now.py` + `reranker/hp_now_queue.py` (→ `analysis/hp_now.json`) |
| 160 ms re-test on our detectors | `features/fine_extract.py` (columns), `detector/fine160_branch.py`, `detector/train_f160.py`, `detector/cache_f160.py`, `reranker/fine160_pool.py`, `reranker/fine160_queue.py` (→ `analysis/fine160_detectors.json`, `analysis/fine160.json`), `reranker/fine160_nov.py` (non-overlapping host → `analysis/fine160_nov_detectors.json`); `reranker/gmemb.py --ref` |
| Test-set scoring | `reranker/bm_final.py` (RRM), `reranker/final_now.py` + `reranker/final_now_queue.py` (final system), `reranker/test_extra.py` (descriptive development-test rows: KAIST rules, score-only, KAIST candidates + re-ranker, by length), `reranker/test_diag.py` (12 re-ranker seeds and churn: why the detector's step is not measurable on development-test) |

## Data release v1 (for continuing experiments)

Everything the final system and every ablation read, except the raw audio: our M2D-CLAP features, KAIST System 3's
exported candidates and encoder memories, labels, our detectors' weights and candidates, the cross-fitted memories
(lossless, only the 1 Hz frames the re-ranker reads) and the ready-made final re-ranker inputs. About 13 GB in three
tar files on Google Drive: **[Google Drive folder](https://drive.google.com/drive/folders/1cF2ZDAp6ArfCJ3QESHF9bzsfi5DxPvmT?usp=drive_link)**.

| Archive | Contents |
|---|---|
| `task6_data_v1_features.tar` | `assets/`: M2D-CLAP features (`audio_1hz`, `audio_2hz_odd`, `audio_2s_1hz`, text) and the NTHU M2D audio frames used by the `m2d` / `both` arms |
| `task6_data_v1_memories.tar` | `runs/rerank_v2/xfit/mem/`: detector encoder memories per query (fold and full models, train / val / test) |
| `task6_data_v1_rest.tar` | `manifests/` (labels, KAIST config, feature checksum receipts) and `runs/` (KAIST exports, detector weights and candidates, folds, final re-ranker inputs) |

Raw audio is not included (CASTELLA and Clotho-Moment are about 45 GB); get it from the official dataset pages if
you need to re-extract features. The data release is enough for everything below except the detector-window study:
its three new feature grids and three new detectors (H, V, F) are not in v1 and need the raw CASTELLA audio
(`features/win_extract.py`, then `reranker/win_queue.py`); likewise the 160 ms re-test needs the raw audio for its columns (`features/fine_extract.py`, step 6 below).

Set-up (Windows, PowerShell; other systems: same steps with your shell's syntax):

```powershell
# 1. extract the three archives into one folder, e.g. D:\task6_data_v1
tar -xf task6_data_v1_features.tar -C D:\task6_data_v1
tar -xf task6_data_v1_memories.tar -C D:\task6_data_v1
tar -xf task6_data_v1_rest.tar -C D:\task6_data_v1
# 2. check every file (21,327 files; expected: "21327 OK, 0 missing, 0 different")
python tools/verify_data.py verify D:\task6_data_v1
# 3. point the code at it (every script reads DCASE_ROOT)
$env:DCASE_ROOT = "D:/task6_data_v1"
```

The SHA-256 of each archive is in `docs/data_v1_archives.sha256`.

Environments: `envs/MLenv.yml` (re-ranker, analysis; Python 3.11, PyTorch 2.11 + CUDA 12.8) and `envs/dl_mid.yml`
(detectors; Python 3.10, PyTorch 2.5.1 + CUDA 12.1, `triton-windows` for the BiMamba scan kernels):
`conda env create -f envs/MLenv.yml`.

**Reproduction check (about 1 minute on one GPU).** From `reranker/`, with `MLenv`:

```powershell
python -B -X utf8 train_xm.py --versions pool3Msemkrmxm --name RRM_s2023 --seed 2023 --inputs pool3Msemkrmxm --pointwise --epochs 20
```

Expected in `runs/rerank_v2/runs/RRM_s2023/summary.json`: best epoch 3, validation first hits 175 (of 341),
top-10 250, mAP 37.84. On our machine a run from the release was bit-identical to the original
(`val_scores.json` SHA-256 starts `b38bb666cbabff20`, `best.pth` `f7670771f8edb02d`); on other GPUs expect the same
numbers up to small floating-point differences.

The final system `RRM_noW` reads RRM's input without the 2-second-window detector; build it from the release first:

```powershell
python -B -X utf8 bm_ablate.py d3
python -B -X utf8 train_xm.py --versions pool3Msemkrmxm_d3 --name RRM_noW_s2023 --seed 2023 --inputs pool3Msemkrmxm_d3 --pointwise --epochs 20
```

Expected in `RRM_noW_s2023/summary.json`: best epoch 4, validation first hits 180, top-10 252, mAP 38.88 (summary values
are before de-duplication); original `val_scores.json` SHA-256 starts `590c297c68c8663b`, `best.pth` `2224e71f4b14f923`.
`final_now.py build` makes its test input from the release's `pool3MsemkrmxmF` files.

What was checked before release (all from the release folder alone, with every read outside it logged; none occurred):
- `bm_pool.py` → `xin.py sem` → `gmemb.py` (both families) → `mmerge.py` rebuild the final inputs bit for bit
  (41 files, train / val / test);
- `bm_ablate.py` and `bm_hp.py` rebuild every ablation and hyper-parameter input bit for bit (86 files);
- `detector/xfit_cache.py RM2023` reproduces the overlapping-window detector's candidates for train / val / test exactly;
- one epoch of detector training (`detector/train_v.py --exp G2R ...`, command in `reranker/ex_queue.py`) runs and
  matches the original epoch 1 (same hits; training loss equal to 8 significant digits).

## Running it

The code was run on Windows with two conda environments: `dl_mid` (detector training, CUDA, Triton
kernels) and `MLenv` (re-ranker, analysis). All paths are under one data root, taken from the environment variable
`DCASE_ROOT` (default `D:/DCASE2026_Task6`, our working tree); absolute paths stored in run configs are mapped onto it.
The queue scripts start sub-jobs with the interpreters in `TASK6_ML_PYTHON` (MLenv) and `TASK6_DL_PYTHON` (dl_mid);
both default to the Python running the queue.

1. Features: `features/prepare.py` fetches and verifies M2D-CLAP; stage 1 of `detector/full_queue.py`
   (`features/bulk_audio.py`) encodes every CASTELLA waveform on three grids — 1 s windows (`audio_1hz`), 1 s windows
   shifted by 0.5 s (`audio_2hz_odd`, which with `audio_1hz` gives the overlapping 0.5 s hop) and 2 s windows
   (`audio_2s_1hz`), all centred at 0.5 + k s. `detector/build_overlay.py` / `extract_testtime.py` are only for the
   complete 1,347-query development-test run.
2. Detectors (BiMamba, seed 2023, 200 epochs, parent = our KAIST-recipe Clotho-Moment pre-training):
   `detector/train_v.py --exp G2R --audio-dir .../audio_1hz --triton ...` (overlapping window) and
   `--exp G1 --audio-dir .../audio_2s_1hz` (2 s window); fold models use `--train-qids xfit/folds/train_f{k}.txt`.
   The full commands are in `reranker/ex_queue.py` (`mdetector`) and `reranker/kfit_queue.py`.
3. Final system and every ablation (12 re-ranker seeds each): `python -B -X utf8 reranker/bm_queue.py`
   (resumable; `--prep` builds caches and pools only), then `reranker/bm_check.py` writes `analysis/bm.json`.
   Hyper-parameter arms: `reranker/bm2_queue.py` → `analysis/bm2.json`. With the data release the detector caches
   and the final inputs already exist and are skipped; the ablation inputs are rebuilt.
4. Detector-window study: `features/win_extract.py check 12` (must pass), `features/win_extract.py run H V F`
   (M2D-CLAP environment; set `TASK6_DL_PYTHON` / `TASK6_ML_PYTHON`), then `python -B -X utf8 reranker/win_queue.py`:
   trains the three new detectors (about 0.5–0.7 h each), builds the superset pool, runs the forward selection and
   writes `analysis/win.json`. Test run of the final system: `reranker/final_now.py build`, then
   `reranker/final_now_queue.py` → `final/now_final_report.json`.
5. Checks on the final system: `python -B -X utf8 reranker/audit_queue.py` (after step 4; resumable, pause with
   `xfit/STOP_REQUESTED`). Batch 1 writes `analysis/audit1.json`; batch 2 trains four detectors one at a time
   (about 0.5–0.7 h each; two at once need more than 32 GB of memory) and writes `analysis/audit2.json`.
   Outside range and hyper-parameters on the final system (CPU input builds, then 12 seeds per arm):
   `python -B -X utf8 reranker/outer_queue.py` → `analysis/outer.json`; `python -B -X utf8 reranker/hp_now_queue.py`
   → `analysis/hp_now.json`. Both need only the data release.
6. 160 ms re-test: `features/fine_extract.py check 12` (must pass), `features/fine_extract.py run` (M2D-CLAP
   environment; writes `assets/castella/fine160/{even,odd}`, about 7.2 GB, and `assets/castella/winext/C160`, about
   2.1 GB; not in data release v1, needs the raw CASTELLA audio), then `python -B -X utf8 reranker/fine160_queue.py`
   (self-check, five detectors one at a time, pools, 12 seeds per system arm → `analysis/fine160_detectors.json`,
   `analysis/fine160.json`) and `python -B -X utf8 reranker/fine160_nov.py` (non-overlapping host →
   `analysis/fine160_nov_detectors.json`).

Each re-ranker run takes about 45 s on one GPU; the whole ablation set (14 systems × 12 seeds) about 2–3 hours.
