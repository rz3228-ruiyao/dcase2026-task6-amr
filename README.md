# DCASE 2026 Task 6 — Audio Moment Retrieval: multi-detector candidates + a learned re-ranker

CS-GY 6933 Machine Listening, final project. Team: Xiaoyi Xu, Ruiyao Zhang, Haosen Sun, Haoyu Chen.

Given a long recording (1–5 min) and a text query, the system returns up to ten time intervals ranked by relevance.
The official metric is R1@0.7: the share of queries whose top interval has IoU ≥ 0.7 with a reference interval.

## Current pipeline

The selected system **C3** makes two changes. First, a text-conditioned gate fuses seven fine
features (about 160 ms apart) into each 1 s window of the additional detector, with a 0.5 s hop.
Second, a learned re-ranker scores the joint pool of KAIST and gated detector proposals.

Use the **frozen, released KAIST System 3 encoder** for every candidate. Its 1 Hz memory is read once per
query from the official-model export. Four 256-dimensional vectors summarize the interval, its left and
right boundaries, and the surrounding audio. The extra detector supplies ten intervals and their scores
with source ID 2. KAIST's refined slots and saliency proposals retain IDs 0 and 1. No fold models or
additional memory encoders are trained.

The learned re-ranker combines region features, query tokens, source embeddings, five interval and
confidence features, and six semantic and novelty features. It predicts candidate IoU with pointwise
binary cross-entropy on soft targets. Rank by score, discard exact interval duplicates, then take up to ten.

### Frozen development-test results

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

R and RG share the same overlapping window grid. Only RG uses the gate. Relative to A0, C3
improved R1@0.7 by 7.44 percentage points (95% interval 5.54 to 9.31). On the same KAIST pool,
re-ranking alone improved it by 6.53 points (A1 minus A0). The gate's incremental effect after
re-ranking was uncertain at +0.11 points (C3 minus C1, 95% interval −0.39 to 0.63).
Intervals use 5,000 paired recording-level bootstrap samples with the checkpoints held fixed.

The [evaluation driver](devtest/run.ps1) runs Check, Infer and Score as separate phases.
Check reproduced the validation outputs of 6 detectors and 84 re-rankers. Infer sealed all 97
prediction files before Score read the reference labels. Replaying these scripts requires the
original experiment workspace and frozen artifacts described by [the path definitions](devtest/protocol.py).
Checkpoints, audio and per-query outputs are external to this repository.

### Paired validation study

| Detector candidates | Hop for 1 s windows | 160 ms gate | Six features | Fits |
|---|---:|---|---|---:|
| K | 1 s | off | included | 36 |
| KG | 1 s | on | included | 36 |
| R | 0.5 s | off | included | 36 |
| RG | 0.5 s | on | included | 36 |
| R0 | 0.5 s | off | zeroed | 36 |

Each condition pairs detector seeds 2023, 42 and 17 with the same twelve ranking seeds
(2023, 42, 17, 7, 99, 123, 11, 13, 19, 29, 31, 37). The gate has a fixed CPU initialization
that preserves the detector's CPU and GPU RNG streams. Only the six scalar inputs differ between R and R0.
The gate effect is KG minus K and RG minus R. Their difference estimates the interaction. The six-feature
contrast R minus R0 applies to the ungated overlapping detector only.

Use the common 2,069 training queries and 341 validation queries. Training proposals are in-sample for the
added detector. The validation recordings are disjoint from training. Select the earliest epoch maximizing
validation R1@0.7 over 200 detector epochs and 20 ranking epochs. Report paired changes by detector seed,
including 42 and 17 separately from the exploratory 2023 run. Recording bootstrap intervals condition on
the selected checkpoints. These are development comparisons. No development-test runs are part of this study.

### KAIST-only comparisons

After the 180 detector-based fits, the same 12 ranking seeds are used for 12 conditions on the
original KAIST candidates alone (144 additional fits). All use the same 2,069 / 341 queries.
The full control uses four regions, six extra features, both KAIST sources and pointwise IoU training.
Each remaining row changes one factor relative to that control.

| Factor | Alternatives |
|---|---|
| Loss | Listwise cross-entropy |
| Six features | Zeroed |
| Attention | Remove candidate self-attention or text cross-attention separately |
| Regions | Mask all regions except the interior |
| Audio features | M2D-CLAP alone or concatenated with frozen memory |
| Boundary half-width | 1 or 4 seconds instead of 2 |
| Candidate sources | Decoder only or saliency only |

Run `reranker/kaist_ablation.py` with the output directory containing the KA_K2023 train and
validation inputs. It discards all detector entries before constructing the nine distinct input pairs.
Loss and attention variants reuse the full control input. Use `--source-count 3` to keep the source
embedding table identical in size to the detector study. Source 2 is unused in these 144 fits.
Evaluate coverage alongside ranking for the two source restrictions. Only the full KAIST-only control
was used for the A1 development-test row above.

### Running one current condition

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

## Historical experiments

The v1 pipeline, figures and scores below describe earlier experiments. They do not establish the effects
of any component in the current frozen-memory study. Earlier gated detector runs reset the CUDA seed
during branch initialization, so their seed comparisons are superseded.

<details>
<summary>Archived v1 methods, data release and commands</summary>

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
[docs/RESULTS.md](docs/RESULTS.md#160-ms-fine-features).

Results, ablations and the exact experimental protocol: [docs/RESULTS.md](docs/RESULTS.md) and
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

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

Figures (made by `tools/make_figures.py`): [system overview](docs/figures/fig1_overview.png),
[re-ranker](docs/figures/fig3_reranker.png), and the [160 ms branch](docs/figures/fig2_branch.png) that was tested but is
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
| `docs/` | Results, experimental design, architecture figures, and `file_map.json` (every file here → its path and SHA-256 in our working tree). |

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

</details>
