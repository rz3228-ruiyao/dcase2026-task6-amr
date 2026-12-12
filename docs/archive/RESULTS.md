# Results for the v1 study

> Archived v1 study. See the [current frozen KAIST protocol](../../README.md#current-pipeline) for the paired validation design. The v1 scores below belong to the earlier pipeline.

Validation numbers are counts of queries (out of 341 unless stated) averaged over 12 re-ranker seeds; brackets are 95%
recording-bootstrap intervals of the paired difference. See EXPERIMENTS.md for the protocol and decision rule.

## Final system

The final system is **RRM without the 2-second-window detector** (`RRM_noW`): pool = KAIST orange + green + the
overlapping-window detector; everything else as RRM (both fold memories, the same re-ranker). It replaced RRM after the
detector-window study below, by the rule fixed before that study. RRM (with the 2-second-window detector as well) is
kept in the tables as the previous final system; the two ablation blocks and the hyper-parameter arms were run on RRM,
and the ablations were then repeated on `RRM_noW` ("Checks on the final system" below).

Validation, 341 queries. "First" = queries whose top-ranked interval has IoU ≥ 0.7 with a reference (R1@0.7 × 341);
"R1@0.5" likewise at IoU ≥ 0.5; "top-10" = queries with any of the ten outputs at IoU ≥ 0.7; mAP = official
`mAP@[0.5:0.95]`. Source: `analysis/bm.json` (SHA-256 prefix `da7f4a55`, written by `reranker/bm_check.py`).

| System | First | R1@0.7 (%) | R1@0.5 (queries) | Top-10 | mAP |
|---|---:|---:|---:|---:|---:|
| KAIST System 3, released rule K (orange only) | 115 | 33.7 | 173 | 205 | 29.03 |
| KAIST System 3, released rule G (orange + green, authors' fusion) | 118 | 34.6 | 180 | 231 | 31.42 |
| RRM's 4-detector pool ranked by the detectors' own scores (no re-ranker) | 137 | 40.2 | 193 | 246 | 35.01 |
| RRM, previous final system (mean of 12 seeds) | 177.0 | 51.9 | 218.6 | 251.6 | 39.85 |
| **Final system `RRM_noW`** (mean of 12 seeds) | **178.83** | **52.4** | 221.0 | 251.8 | 40.40 |

- `RRM_noW` per seed (2023, 42, 17, 7, 99, 123, 11, 13, 19, 29, 31, 37): 180, 175, 179, 183, 182, 176, 178, 177, 179, 176, 182, 179.
  Best epochs: 4, 2, 5, 5, 6, 8, 3, 4, 5, 2, 6, 7. Pool coverage 267 of 341; 24.4 candidates per query.
- RRM per seed: 175, 180, 177, 178, 177, 176, 177, 176, 179, 175, 177, 177; best epochs 3, 19, 5, 6, 6, 7, 12, 3, 5, 4, 9, 3.
  Pool coverage 272 of 341 (upper bound for "first"); 34.4 candidates per query. Without the exact de-duplication of the
  output: first 177.0, top-10 247.7, mAP 38.00.
- `RRM_noW` − RRM: +1.83 [−3.7, +7.2], 9 seeds up / 1 down: not distinguishable by the rule (see the window study).

### Test set (development-test split, 1,347 queries)

Each configuration was fixed on validation before its test run; nothing was selected on test. RRM was scored first
(source `final/bm_final_report.json`, SHA-256 prefix `26120ac1`, `reranker/bm_final.py`, code prefix `a00d7512`); after the
window study replaced it, `RRM_noW` was scored once (source `final/now_final_report.json`, SHA-256 prefix `347f772f`,
`reranker/final_now.py`, code prefix `deff7d09`). The test models (`FINAL_RRM_s{2023,42,17}`, `FINAL_RRMnoW_s{2023,42,17}`,
`train_xm.py --final`) reproduce their validation runs' best epoch and validation first hits (checked by the scripts;
`final_now.py` also re-scores RRM and asserts the earlier numbers). 14 of the 1,347 queries have no audio for our features;
for those the output of a re-ranker trained on the KAIST candidates only (same seed) is used.

| System | First (of 1,347) | R1@0.7 (%) | Top-10 | mAP |
|---|---:|---:|---:|---:|
| KAIST System 3, released rule G (orange + green, authors' fusion) | 445 | 33.0 | 820 | 28.88 |
| Re-ranker on the KAIST candidates only (mean of 3 seeds) | 524.3 | 38.9 | 837.0 | 30.74 |
| RRM, previous final system (mean of 3 seeds) | 585.0 | 43.4 | 935.7 | 33.83 |
| **Final system `RRM_noW`** (mean of 3 seeds) | **575.0** | **42.7** | 932.7 | 33.99 |

- `RRM_noW` per seed (2023, 42, 17): first 581, 565, 579; mAP 34.28, 33.53, 34.16; top-10 930, 934, 934.
  Pool coverage on test: 968 of 1,347 queries have a candidate with IoU ≥ 0.7.
- RRM per seed: first 585, 584, 586; mAP 34.00, 33.48, 34.02; top-10 936, 933, 938. Pool coverage 1,023 of 1,347.
- `RRM_noW` − RRM on test (descriptive only): first −10.0 [−24.3, +5.0] (per seed −4, −19, −7); mAP +0.16; top-10 −3.0.
- Secondary count (older protocol: the system only on the 1,185 queries of the first frozen test cache, the KAIST-only
  re-ranker on the other 162): `RRM_noW` first 566.7, mAP 33.40; RRM first 573.3, R1@0.7 42.6%, top-10 915.0, mAP 33.15;
  difference −6.7 [−20.0, +7.0].
- The development-test split was scored nine times over the project (earlier systems included), always for a
  configuration fixed beforehand (the eighth look only added the descriptive rows below, the ninth was a diagnosis;
  the final system was frozen before both); `RRM_noW` was chosen on validation by a step-wise search, so its validation number is
  optimistic.
- The validation numbers include choosing the best of 20 epochs on validation; picking the epoch on half of the
  recordings and counting on the other half gives 174.25 instead of 178.83 ("Epoch selection on validation" below).

### Development-test: the contribution breakdown (eighth look, descriptive)

The report's main metric is development-test R1@0.7, so the rows that existed only on validation were scored on
development-test once, fixed beforehand and with nothing selected (`reranker/test_extra.py`, code prefix `54b8efdc`;
source `final/test_extra_report.json`, SHA-256 prefix `38dc1398`). Same protocol as the final system's test run: the
1,333 queries with features use each system, the 14 without audio the same-seed KAIST-only re-ranker; outputs exactly
de-duplicated, top 10. `FINAL_RRMnoRW_s{2023,42,17}` (KAIST candidates only, the final re-ranker and its two memories;
input `pool3MsemkrmxmF_d23`) reproduce `RRM_noRW`'s best epoch and validation first hits; the final system reproduces
the seventh look (581 / 565 / 579).

| System (1,347 queries; re-rankers: mean of 3 seeds) | First | R1@0.7 (%) | R1@0.5 | Top-10 | mAP | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| KAIST System 3, released rule K (orange only) | 420 | 31.2 | 652 | 716 | 26.07 | 716 |
| KAIST System 3, released rule G (authors' fusion) | 445 | 33.0 | 673 | 820 | 28.88 | 861 |
| Final pool ranked by the detectors' own scores (no re-ranker) | 459 | 34.1 | 685 | 886 | 30.57 | 968 |
| KAIST candidates, final re-ranker (`RRM_noRW`) | 567.67 | 42.1 | 779.67 | 851.67 | 33.20 | 861 |
| **Final system `RRM_noW`** | **575.0** | **42.7** | 782.33 | 932.67 | 33.99 | 968 |

- `RRM_noRW` per seed: first 566, 578, 559. Final system − `RRM_noRW` (the overlapping-window detector's contribution,
  descriptive): +7.33 [−10.0, +25.0], per seed +15, −13, +20; on validation the same step is +11.25 (12/12 seeds up).
- First hits by length of the longest reference (short ≤ 3 s: 366 queries, mid 3–10 s: 416, long > 10 s: 565):
  rule G 72 / 127 / 246; score-only 74 / 135 / 250; `RRM_noRW` 105.33 / 159.0 / 303.33; final system 101.67 / 170.33 / 303.0.
  On validation the detector's step was mostly on short events (+6.1); on development-test it is on mid-length events.

### Development-test: why the detector's step is not measurable (ninth look, diagnostic)

Fixed beforehand; the final system is frozen and the locked 3-seed test numbers above stay as they are
(`reranker/test_diag.py`, code prefix `35a097f4`; source `final/test_diag_report.json`, SHA-256 prefix `31c34b12`).
Nine more re-ranker seeds (7, 99, 123, 11, 13, 19, 29, 31, 37) for the final system and for `RRM_noRW` (each reproduces its
validation run's best epoch and first hits), plus `FINAL_RRpoint` for the 14 queries without audio; the detector is the
same (seed 2023).

| 12 re-ranker seeds, development-test | First | R1@0.7 (%) | R1@0.5 | Top-10 | mAP |
|---|---:|---:|---:|---:|---:|
| KAIST candidates, final re-ranker (`RRM_noRW`) | 566.5 | 42.06 | 781.08 | 851.0 | 33.22 |
| Final system `RRM_noW` | 569.17 | 42.25 | 783.92 | 931.0 | 33.94 |

- Final − `RRM_noRW`: +2.67 [−11.9, +17.3], 6 seeds up / 5 down / 1 equal: not measurable (validation: +11.25, 12/12 up).
  Top-10 +80 and mAP +0.72 in the same direction on every seed. The first three seeds were high (+7.33 over 3 seeds).
- Churn (mean per seed) when the detector's candidates are added:

| Split | Gained first hits | Lost first hits | Net | Gained with a detector-only top | Lost with a detector-only top | Hit share on queries only the detector covers |
|---|---:|---:|---:|---:|---:|---:|
| validation (341) | 24.92 | 13.67 | +11.25 | 20.42 | 10.17 | 39.4% (of 30) |
| development-test (1,347) | 68.5 | 65.83 | +2.67 | 45.25 | 42.67 | 20.5% (of 107) |

  "Detector-only" = the top interval is not among the KAIST candidates of that query. The re-ranker puts a detector-only
  candidate first in about a third of the queries (development-test 426.75 of 1,347; validation 133.33 of 341); on
  development-test that fixes about as many queries as it breaks, on validation twice as many.
- Validation was favourable for this step in several ways: the window was chosen on validation; the detector seed 2023 is
  the best of three on validation (seeds 42 / 17 give +7.84 / +6.59 for the same step); epochs are chosen on validation.

## Block 1 — several detectors on the input side

Each arm is RRM with one thing removed; "Δ" = arm − RRM in first hits, mean of 12 seeds, with the 95% recording-bootstrap
interval; "seeds" = how many of the 12 seeds went down / up. "Halves" = Δ on the first six seeds and on the last six.
Coverage = queries with a candidate at IoU ≥ 0.7.

| Arm | What is removed | Coverage | Candidates / query | First | Δ first [95% CI] | Seeds ↓ / ↑ | Halves | Top-10 | mAP | Verdict (pre-registered rule) |
|---|---|---:|---:|---:|---|---:|---|---:|---:|---|
| — | nothing (RRM) | 272 | 34.4 | 177.0 | — | — | — | 251.6 | 39.85 | — |
| `noO` | KAIST refined slots | 260 | 24.4 | 173.75 | −3.25 [−8.4, +2.0] | 11 / 0 | −3.5 / −3.0 | 247.7 | 39.56 | removing it hurts |
| `noG` | KAIST saliency proposals | 260 | 30.0 | 172.0 | −5.0 [−11.6, +0.9] | 12 / 0 | −5.0 / −5.0 | 246.5 | 38.42 | removing it hurts |
| `noR` | overlapping-window detector | 258 | 24.4 | 168.25 | −8.75 [−16.2, −1.8] | 12 / 0 | −9.5 / −8.0 | 249.0 | 39.59 | removing it hurts |
| `noW` | 2-second-window detector | 267 | 24.4 | 178.83 | +1.83 [−3.7, +7.2] | 1 / 9 | +2.0 / +1.67 | 251.8 | 40.40 | not measurable |
| `noRW` | both of our detectors | 237 | 14.4 | 167.58 | −9.42 [−19.7, +0.5] | 12 / 0 | −8.5 / −10.33 | 235.3 | 38.42 | removing them hurts |
| `kmem` | overlapping-window memory (keep KAIST-recipe memory only) | 272 | 34.4 | 174.25 | −2.75 [−6.9, +1.2] | 9 / 1 | −3.0 / −2.5 | 252.2 | 39.89 | not measurable (below 3) |

## Detector-window study

Which audio windows should our own detectors use? Block 1 showed the overlapping-window detector matters and the
2-second one is not measurable, but RRM's two windows had never been chosen against alternatives. Six BiMamba detectors,
all trained with the same command (KAIST recipe, seed 2023, 200 epochs, same parent, same training list), differ only in
the M2D-CLAP window and hop:

| Letter | Window / hop | Detector | Features |
|---|---|---|---|
| K | 1 s / 1 s | K2023 (KAIST-recipe detector) | `audio_1hz` |
| R | 1 s / 0.5 s (overlapping) | RM2023, in RRM | `audio_1hz` + `audio_2hz_odd` |
| W | 2 s / 1 s | WM2023, in RRM | `audio_2s_1hz` |
| H | 0.5 s / 0.5 s | HM2023, new | new grid (`features/win_extract.py`) |
| V | 2 s / 0.5 s | VM2023, new | new odd grid + `audio_2s_1hz` |
| F | 4 s / 1 s | FM2023, new | new grid |

The new grids use the same frozen M2D-CLAP and trimming; the extractor first re-encoded the existing 1 s odd and 2 s
grids for 12 recordings (max abs difference 6.7e-6). Each detector adds its top 10 candidates; KAIST orange + green
are always in the pool and the memory is fixed to RRM's (KAIST-recipe folds + overlapping-window folds). Each arm is
the re-ranker with 12 seeds, validation only. Search (fixed before the runs): start from the KAIST pool; at each step
add each remaining detector separately and keep the best addition that passes the decision rule (≥ +3 first hits and
≥ 8/12 seeds up); stop when none passes; then try removing each member. Source: `analysis/win.json` (SHA-256 prefix
`dca97903`, `reranker/win_queue.py`).

Each detector's own first candidate on validation (no re-ranker; R1@0.7 hits of 341, and queries where any of its 10
candidates reaches IoU ≥ 0.7): R 137 / 221, V 138 / 219, F 131 / 202, K 130 / 190, H 129 / 201, W 124 / 200.

Step 1 — added to the KAIST pool (first 167.58, coverage 237):

| Added | First | Δ first [95% CI] | Seeds ↑ / ↓ | Coverage | Passes |
|---|---:|---|---:|---:|---|
| **R** | **178.83** | +11.25 [+2.8, +20.6] | 12 / 0 | 267 | yes (chosen) |
| H | 177.5 | +9.92 [+2.0, +18.2] | 12 / 0 | 261 | yes |
| V | 176.42 | +8.83 [+0.2, +17.9] | 12 / 0 | 270 | yes |
| K | 176.0 | +8.42 [+1.9, +15.3] | 12 / 0 | 257 | yes |
| F | 175.33 | +7.75 [+0.2, +15.5] | 12 / 0 | 265 | yes |
| W | 168.25 | +0.67 [−8.0, +9.1] | 7 / 4 | 258 | no |

Step 2 — added to KAIST + R (first 178.83):

| Added | First | Δ first [95% CI] | Seeds ↑ / ↓ | Coverage | Passes |
|---|---:|---|---:|---:|---|
| H | 180.75 | +1.92 [−2.6, +6.7] | 8 / 2 | 275 | no |
| K | 180.5 | +1.67 [−2.0, +5.8] | 8 / 3 | 272 | no |
| V | 180.5 | +1.67 [−4.1, +7.4] | 8 / 4 | 276 | no |
| F | 179.5 | +0.67 [−4.2, +5.4] | 7 / 4 | 274 | no |
| W (= RRM) | 177.0 | −1.83 [−7.2, +3.7] | 1 / 9 | 272 | no |

Removal check: removing R from KAIST + R gives −11.25 [−20.6, −2.8], 0 / 12 up, so R stays. Selected set: {R}.
Compared with RRM it is +1.83 [−3.7, +7.2] (9 up / 1 down): not distinguishable, with one detector fewer, so by the
rule fixed beforehand the final system became KAIST + R (`RRM_noW`). No new window entered, so the optional step with
fold memories of a new window was not run.

Notes (facts only):
- Every single window helps the KAIST pool except W; once R is in, no second window adds a measurable gain.
- The step-wise search picks the best of several arms on the same 341 queries, so the selected arm's validation
  number is optimistic; the test run of `RRM_noW` is above.
- The arms run four at a time on one GPU (`reranker/par_run.py`); four seeds of RRM run that way gave byte-identical
  validation scores to the serial runs, and four serial re-runs after the study (`RRM_noW` and `WIN_RH`, seeds 2023
  and 42) matched as well. Crashed runs (native crashes of the machine) were moved aside and re-run from scratch.

## Checks on the final system

The two blocks were run on RRM; after the window study changed the final system, their ablations were repeated on
`RRM_noW`, together with checks the blocks had not covered. All arms and decision rules were fixed before the runs;
validation only, 12 re-ranker seeds per arm, the same paired bootstrap and decision rule. Batch 1:
`reranker/final_ablate.py` (inputs), `reranker/curve_xm.py` (per-epoch hits), `reranker/audit_queue.py` →
`analysis/audit1.json` (SHA-256 prefix `8e6a9d33`). Batch 2: four more detectors, `reranker/seed_pool.py` (pool), the same
queue → `analysis/audit2.json` (SHA-256 prefix `11da38e8`). Checks run by the scripts: every `final_ablate.py` input
first reproduces `RRM_noW`'s input file for file and then makes its one change; `seed_pool.py`'s pool reproduces the
KAIST part of RRM's pool, and its `Rxf` arm reproduces `RRM_noW`'s validation files.

### Ablations repeated on the final system

Same columns as the blocks; Δ = arm − `RRM_noW`. Top-10 and mAP here are before the exact de-duplication of the output
(`RRM_noW` before de-duplication: top-10 250.0, mAP 38.83). The last column is the same arm's Δ on RRM.

| Arm | Change | Coverage | First | Δ first [95% CI] | Seeds ↓ / ↑ | Top-10 | mAP | Verdict (pre-registered rule) | Δ on RRM |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| — | nothing (`RRM_noW`) | 267 | 178.83 | — | — | 250.0 | 38.83 | — | — |
| `noR` | overlapping-window detector (KAIST pool only) | 237 | 167.58 | −11.25 [−20.6, −2.8] | 12 / 0 | 235.3 | 37.63 | removing it hurts | −8.75 |
| `list` | listwise loss instead of pointwise IoU regression | 267 | 171.33 | −7.5 [−12.6, −2.5] | 11 / 0 | 251.0 | 39.08 | pointwise is better | −5.17 |
| `noO` | KAIST refined slots | 247 | 172.17 | −6.67 [−13.9, 0.0] | 12 / 0 | 242.9 | 38.88 | removing it hurts | −3.25 |
| `nosem` | no 6 CLAP / novelty numbers | 267 | 173.42 | −5.42 [−12.2, +0.8] | 11 / 1 | 249.3 | 37.78 | removing it hurts | −7.42 |
| `noG` | KAIST saliency proposals | 253 | 174.58 | −4.25 [−11.4, +2.6] | 10 / 2 | 246.8 | 37.54 | removing it hurts | −5.0 |
| `notextsem` | no text cross-attention and no 6 numbers (no text path at all) | 267 | 174.58 | −4.25 [−11.2, +2.2] | 11 / 1 | 248.3 | 37.77 | removing it hurts | — |
| `inside` | inside segment only (edges and outside masked) | 267 | 174.67 | −4.17 [−12.1, +3.7] | 10 / 1 | 252.2 | 38.25 | removing edges/outside hurts | −4.0 |
| `noset` | no self-attention between candidates | 267 | 175.92 | −2.92 [−6.1, 0.0] | 7 / 2 | 249.2 | 38.85 | not measurable (below 3) | −2.75 |
| `kmem` | KAIST-recipe fold memory only | 267 | 176.58 | −2.25 [−6.6, +2.1] | 9 / 2 | 250.3 | 38.69 | not measurable | −2.75 |
| `noxf` | memories from full-data detectors instead of cross-fitted folds | 267 | 177.5 | −1.33 [−8.3, +5.2] | 8 / 3 | 244.0 | 37.81 | not measurable (first); top-10 −6.0 | −0.83 |
| `rmem` | overlapping-window fold memory only | 267 | 177.75 | −1.08 [−3.8, +1.5] | 7 / 3 | 249.3 | 38.78 | not measurable | — |
| `nosrc` | source label of each candidate set to zero | 267 | 178.25 | −0.58 [−3.2, +2.2] | 6 / 5 | 250.2 | 38.97 | not measurable | — |
| `notext` | no cross-attention to the text | 267 | 178.42 | −0.42 [−2.8, +2.1] | 6 / 5 | 249.3 | 38.96 | not measurable | +0.33 |
| `nop` | detectors' scores not given | 267 | 178.92 | +0.08 [−3.5, +4.0] | 7 / 4 | 249.3 | 38.94 | not measurable | +1.5 |

Notes (facts only):
- No arm is better than `RRM_noW` by the rule, so no part of the final system is removed.
- Every verdict is the same as on RRM. `noR` here removes our only detector (on RRM the 2-second-window detector stayed).
- Only `noR` and `list` have a bootstrap interval that excludes zero.
- Removing the text cross-attention alone does nothing measurable (−0.42); removing the 6 numbers alone costs −5.42;
  removing both costs −4.25.
- Re-runs: two runs (`NOW_nosem_s19`, `CURVE_RRMnoW_s7`) hit a native crash of the machine and were moved aside and
  re-run from scratch by `reranker/par_run.py`; one (`NOW_rmem_s19`) failed while Python was still importing torch,
  before writing anything, and was re-run from scratch.

### Epoch selection on validation

Every run keeps the epoch with the best validation first hits, so validation numbers include that choice.
`reranker/curve_xm.py` re-ran `RRM_noW`'s 12 seeds recording each epoch's hits per query (it reproduces the original
runs: same best epochs and first hits, identical validation scores for seed 2023). Split-half check: the validation
recordings are split in two halves (`Random(62026)`); the epoch is picked on one half and counted on the other, both
ways, and the two counts are added.

| Epoch choice | First (mean of 12 seeds) |
|---|---:|
| best epoch on all of validation (reported number) | 178.83 |
| epoch picked on the other half (split-half) | 174.25 |
| last epoch (20) | 162.83 |

- Optimism of the reported validation number from choosing the epoch: about 4.6 queries (1.3 points of R1@0.7).
- Best epochs fall between 2 and 8 of 20. The test models stop at the epoch chosen on validation, so the test numbers
  are not affected by this choice.

### Detector seed: 1 s overlapping window (R) vs 0.5 s window (H)

In the window study H was second at step 1 (177.5 vs 178.83), with one detector seed each. Two more detectors of each
were trained with the exact same command and another seed (42, 17), one at a time. Each pool = KAIST + that detector;
memories as in `RRM_noW`. Rule fixed before the runs: switch to H only if the pooled difference (per-query hits
averaged over the three detector seeds) is ≥ +3 with ≥ 8/12 re-ranker seeds up and H is higher for at least 2 of the
3 detector seeds.

| Detector seed | R | H | H − R |
|---|---:|---:|---:|
| 2023 (window study) | 178.83 | 177.50 | −1.33 |
| 42 | 175.42 | 174.58 | −0.83 |
| 17 | 174.17 | 177.00 | +2.83 |

- Pooled H − R: +0.22 [−6.1, +6.2]; re-ranker seeds 5 up, 5 down, 2 equal (`audit2.json` lists one of the equal seeds
  as up because of a floating-point residue of 3e-14). H is higher for 1 of 3 detector seeds. Decision: keep R.
- The detector seed alone moves the result by up to 4.67 first hits for R (174.17–178.83) and 2.92 for H, of the same
  size as the decision threshold of 3.

### Number of candidates per detector

The final system adds each detector's top 10 candidates. Arms keep only the top 3 or top 5 of the overlapping-window
detector (KAIST candidates unchanged). Rule fixed before the runs: change only if fewer candidates is better.

| Arm | Candidates kept | Coverage | First | Δ first [95% CI] | Seeds ↓ / ↑ | Top-10 | mAP | Verdict |
|---|---:|---:|---:|---|---:|---:|---:|---|
| — | 10 (`RRM_noW`) | 267 | 178.83 | — | — | 250.0 | 38.83 | — |
| `top5` | 5 | 263 | 177.67 | −1.17 [−4.8, +2.3] | 8 / 3 | 252.9 | 39.30 | not measurable |
| `top3` | 3 | 258 | 176.83 | −2.0 [−7.0, +2.8] | 9 / 2 | 251.8 | 39.40 | not measurable |

Decision: keep 10.

### Cross-fitted training candidates

In `RRM_noW` the memories of the training queries are cross-fitted, but the overlapping-window detector's training
candidates come from the detector trained on all training recordings. Arm `Rxf` takes each training query's candidates
from the fold model that did not see its recording (checked: 0 of 2,069 training queries come from a fold model that saw
its recording); validation and test candidates are unchanged. Rule fixed before the runs: change only if better.

| Arm | Coverage | First | Δ first [95% CI] | Seeds ↓ / ↑ | Top-10 | mAP | Verdict |
|---|---:|---:|---|---:|---:|---:|---|
| `Rxf` | 267 | 178.0 | −0.83 [−6.2, +4.5] | 7 / 4 | 250.0 | 39.31 | not measurable; keep |

Batch 2 run notes (facts only): the four detectors were first trained two at a time and exceeded the machine's 32 GB of
memory; they were stopped at a mid-epoch checkpoint and resumed one at a time (`--stop-file` / `--resume` restore the
optimizer, scheduler and random state). No re-ranker run of batch 2 was repeated.

### Outside range and the proposal's hyper-parameters on the final system

The hyper-parameter arms above were run on RRM; these repeat them on `RRM_noW` and add the outside range
(`reranker/outer_queue.py` → `analysis/outer.json`, SHA-256 prefix `82d8a4d2`; `reranker/hp_now_queue.py` →
`analysis/hp_now.json`, prefix `d4d4b2a6`). The re-ranker changes, the candidate pool does not (coverage 267 in every arm).
Top-10 and mAP before de-duplication (`RRM_noW`: 250.0 / 38.83).

| Arm | Change (default) | First | Δ first [95% CI] | Seeds ↓ / ↑ | Top-10 | mAP | Verdict (pre-registered rule) |
|---|---|---:|---|---:|---:|---:|---|
| — | nothing (`RRM_noW`) | 178.83 | — | — | 250.0 | 38.83 | — |
| `o5` | outside range 5 s (10 s) | 178.75 | −0.08 [−2.2, +2.0] | 4 / 3 | 250.33 | 38.93 | not measurable; keep 10 s |
| `o20` | outside range 20 s (10 s) | 178.25 | −0.58 [−3.1, +1.9] | 5 / 2 | 249.58 | 38.86 | not measurable; keep 10 s |
| `noout` | outside segments masked | 177.17 | −1.67 [−3.7, +0.3] | 8 / 2 | 250.83 | 38.79 | not measurable; kept by design |
| `w1` | edge half-width 1 s (2 s) | 178.75 | −0.08 [−3.0, +2.8] | 6 / 5 | 251.25 | 39.02 | not measurable |
| `w4` | edge half-width 4 s (2 s) | 176.25 | −2.58 [−7.4, +2.2] | 8 / 2 | 249.67 | 38.25 | not measurable |
| `m2d` | M2D-CLAP frames instead of detector memory | 168.33 | −10.5 [−19.5, −1.7] | 12 / 0 | 253.83 | 38.36 | detector memory is better |
| `both` | detector memory and M2D-CLAP frames | 177.5 | −1.33 [−5.9, +3.2] | 7 / 3 | 251.42 | 38.79 | not measurable; keep the simpler |
| `d64` | width 64 (128) | 176.75 | −2.08 [−5.0, +0.8] | 9 / 3 | 249.5 | 38.86 | not measurable |
| `d256` | width 256 (128) | 177.58 | −1.25 [−4.1, +1.7] | 7 / 3 | 249.67 | 38.52 | not measurable |
| `l2` | 2 layers (1) | 176.83 | −2.0 [−4.6, +0.5] | 9 / 3 | 249.83 | 38.84 | not measurable |

Decision: no arm is better; the final system keeps detector memory, w = 2 s, outside range 10 s, d = 128, 1 layer.
`m2d` loses first hits on every seed but has the highest top-10 (253.83).

## Block 2 — the re-ranker

Same columns; the candidate pool is unchanged in every arm (coverage 272, 34.4 candidates per query).

| Arm | Change | First | Δ first [95% CI] | Seeds ↓ / ↑ | Halves | R1@0.5 | Top-10 | mAP | Verdict (pre-registered rule) |
|---|---|---:|---|---:|---|---:|---:|---:|---|
| — | nothing (RRM) | 177.0 | — | — | — | 218.6 | 251.6 | 39.85 | — |
| `list` | listwise loss instead of pointwise IoU regression | 171.83 | −5.17 [−10.9, +0.4] | 12 / 0 | −6.0 / −4.33 | 219.1 | 255.5 | 40.89 | pointwise is better for first hits |
| `notext` | no cross-attention to the text | 177.33 | +0.33 [−2.2, +2.9] | 6 / 6 | −0.67 / +1.33 | 219.4 | 251.4 | 40.08 | not measurable |
| `noset` | no self-attention between candidates | 174.25 | −2.75 [−6.1, +0.7] | 12 / 0 | −3.0 / −2.5 | 216.8 | 251.8 | 39.89 | not measurable (below 3) |
| `nop` | detectors' scores not given | 178.5 | +1.5 [−2.7, +5.8] | 1 / 8 | +1.0 / +2.0 | 219.8 | 250.5 | 40.04 | not measurable |
| `nosem` | no 6 CLAP / novelty numbers | 169.58 | −7.42 [−13.8, −1.2] | 12 / 0 | −8.0 / −6.83 | 213.8 | 247.6 | 38.73 | removing it hurts |
| `inside` | inside segment only (edges and outside masked) | 173.0 | −4.0 [−12.2, +4.3] | 11 / 0 | −4.17 / −3.83 | 223.3 | 253.6 | 39.50 | removing edges/outside hurts first hits |
| `noxf` | memories from full-data detectors instead of cross-fitted folds | 176.17 | −0.83 [−8.1, +6.2] | 7 / 3 | −0.67 / −1.0 | 216.4 | 241.7 | 38.94 | not measurable (first); top-10 −9.9 |

Notes (facts only):
- Only `noR` and `nosem` have a bootstrap interval that excludes zero; the other "hurts" verdicts rest on the seed rule
  (≥ 3 queries and ≥ 8/12 seeds).
- `list` and `inside` lose first hits but gain at R1@0.5, top-10 or mAP.
- All 168 re-ranker runs of the two blocks exited normally. One run (`RRM_noG_s123`) was interrupted by an unrelated
  library import error after training and was re-run from scratch; its epoch-20 line and validation scores are identical.

## Hyper-parameters of the re-ranker

Each arm is RRM with one setting changed (`reranker/bm_hp.py`, `reranker/bm2_queue.py`). Source: `analysis/bm2.json`
(SHA-256 prefix `115363cf`, written by `reranker/bm2_check.py`). Same columns as above; Δ = arm − RRM; the candidate
pool is unchanged (coverage 272). RRM uses edge half-width 2 s, detector memory as segment features, d = 128, 1 layer.

| Arm | Change | First | Δ first [95% CI] | Seeds ↓ / ↑ | Halves | R1@0.5 | Top-10 | mAP | Verdict (pre-registered rule) |
|---|---|---:|---|---:|---|---:|---:|---:|---|
| — | nothing (RRM) | 177.0 | — | — | — | 218.6 | 251.6 | 39.85 | — |
| `w1` | edge half-width 1 s | 177.25 | +0.25 [−4.1, +4.5] | 4 / 5 | +0.5 / 0.0 | 219.7 | 251.3 | 39.99 | not measurable |
| `w4` | edge half-width 4 s | 174.17 | −2.83 [−7.5, +1.7] | 9 / 1 | −2.67 / −3.0 | 218.3 | 252.4 | 39.08 | not measurable (below 3) |
| `m2d` | M2D-CLAP audio frames instead of detector memory | 170.33 | −6.67 [−15.6, +2.3] | 12 / 0 | −6.33 / −7.0 | 224.0 | 255.4 | 39.75 | detector memory is better for first hits |
| `both` | detector memory and M2D-CLAP frames concatenated | 176.25 | −0.75 [−6.8, +5.3] | 6 / 5 | −0.33 / −1.17 | 222.8 | 255.3 | 40.12 | not measurable |
| `d64` | width d = 64 | 177.33 | +0.33 [−2.8, +3.4] | 5 / 5 | −1.17 / +1.83 | 219.8 | 253.0 | 39.96 | not measurable |
| `d256` | width d = 256 | 176.17 | −0.83 [−4.1, +2.5] | 7 / 4 | −0.67 / −1.0 | 220.0 | 250.7 | 39.48 | not measurable |
| `l2` | 2 layers | 175.75 | −1.25 [−4.0, +1.4] | 8 / 2 | −2.67 / +0.17 | 219.8 | 252.2 | 39.77 | not measurable |

Notes (facts only):
- No setting beats RRM by the pre-registered rule; RRM's settings were not changed after these runs.
- `m2d` loses first hits but is higher at R1@0.5 (224.0 vs 218.6) and top-10 (255.4 vs 251.6).
- All 84 runs exited normally.

## 160 ms fine features

The proposal's modification 2: give the model audio tokens finer than the 1 s M2D-CLAP frames (7 tokens of 160 ms per
second, re-weighted by a text-conditioned gate) so that short events and boundaries are localised more precisely.
Every variant below was compared with the identical set-up at 1 s resolution; validation set of 338 queries
(the queries whose fine tokens were extracted); the KAIST BiMamba detector throughout.

| Where the finer resolution went | Fine | 1 s (control) | Outcome |
|---|---:|---:|---|
| Re-ranker choosing between the top interval and its ±2 s boundary variants, with a 160 ms vs 1 s text-similarity curve at each end (3 seeds) | 158.0 | 158.7 | −0.7 queries (−0.20 points of R1@0.7, [−1.68, +1.29]); no change |
| Gated 160 ms tokens added to the KAIST input, KAIST frozen (best epoch) | 111 | 108 (released) | the frozen detector treats the new input as noise; later epochs 9–13 lower |
| Same, whole detector fine-tuned (mean first hits, epochs 101–200, 3 seeds) | 100.6 | 99.6 | +1.0 first hits; top-10 coverage +6.3 (188.4 vs 182.2), all 3 seeds |
| Candidates of that fine-tuned detector fed to the re-ranker (proposal's E3; 3 detector seeds × 3 re-ranker seeds) | 143.1 | 145.1 | −2.0 [−11.0, +6.9]; the extra coverage did not become first hits |

Probe (no training): how well a frame separates "inside the event" from "outside" within ±2 s of a reference boundary
(AUC of the text–audio cosine). Clotho-Moment has exact, non-integer boundaries; CASTELLA's are whole seconds.

| Audio vector | CASTELLA (66 short-event queries) | Clotho-Moment (1,000 queries) |
|---|---:|---:|
| 1 s window on the 1 s grid (what the system uses) | 0.812 | 0.792 |
| 160 ms column | 0.690 | 0.705 |
| 0.5 s window, 0.16 s hop | 0.681 | 0.758 |
| 1 s window, 0.16 s hop | 0.775 | 0.795 |

Reading: the 160 ms M2D-CLAP vectors are noisier than the 1 s ones even when the boundaries are exact, so the
problem is the feature, not the whole-second labels; denser sampling of 1 s windows gives no sharper boundary either.

### Re-test on our own detectors

Design in [EXPERIMENTS.md](EXPERIMENTS.md#the-160-ms-fine-features-proposal-modification-2). Validation set of 341
queries, as everywhere else in the final-system work. Self-checks passed: with the branch switched off, epochs 1–2 of
the overlapping-window command (`analysis/fine160_selfcheck.json`, prefix `dde7db68`) and of the non-overlapping command
(`analysis/fine160_nov_selfcheck.json`, prefix `afe1e8c2`) give byte-identical validation predictions.

Detector level (each detector alone, seed 2023; `analysis/fine160_detectors.json`, prefix `21df20d7`, and
`analysis/fine160_nov_detectors.json`, prefix `6010af63`). Short = queries whose references are all ≤ 3 s (66). Start
error = mean |start − reference start| in seconds over the queries whose top interval has IoU ≥ 0.5. Bold = outside the
plain overlapping-window detector's range over three seeds.

| Detector | First | R1@0.5 | Top-10 | Short first | Short top-10 | Start error (s) |
|---|---:|---:|---:|---:|---:|---:|
| KAIST-recipe detector, non-overlapping (`K2023`) | 130 | 176 | 190 | 14 | 23 | 1.52 |
| + gate branch, hidden 128 (`F160Kg`) | 130 | 188 | 210 | 17 | 30 | 1.70 |
| overlapping-window detector, 3 seeds (`RM2023`, `s42`, `s17`) | 132–137 | 174–189 | 195–221 | 13–18 | 23–30 | 1.75–2.26 |
| arm A: centre 160 ms column as input (`C160`) | 127 | 172 | 196 | 13 | 23 | 1.85 |
| + gate branch, hidden 128 (`F160g`) | **147** | **195** | 212 | **23** | **33** | **1.47** |
| + gate branch, hidden 64 (`F160h64`) | **139** | **195** | 214 | **22** | **31** | **1.42** |
| + gate branch, hidden 256 (`F160h256`) | 136 | **192** | 206 | **21** | **34** | 1.91 |
| + softmax scoring (`F160soft`) | 137 | 184 | 206 | 17 | 26 | 2.04 |

Best arm B by the pre-registered key: `F160g`. Non-overlapping host: +0 first hits (rule: ≥ 6), so no system-level run.

System level (`analysis/fine160.json`, prefix `5179ac89`; 12 re-ranker seeds, paired with `RRM_noW`; top-10 and mAP
before de-duplication, `RRM_noW` 250.0 / 38.83, coverage 267):

| Detector | Arm | Coverage | First | Δ first [95% CI] | Seeds ↓ / ↑ | Top-10 | mAP | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---|
| `C160` | `add` (fourth source) | 272 | 180.25 | +1.42 [−2.7, +5.7] | 3 / 8 | 246.75 | 38.18 | not measurable |
| `C160` | `rep` (replaces the overlapping-window detector) | 261 | 176.5 | −2.33 [−10.7, +5.6] | 10 / 1 | 244.58 | 38.68 | not measurable |
| `F160g` | `add` | 275 | 179.5 | +0.67 [−4.6, +6.0] | 6 / 5 | 248.33 | 38.55 | not measurable |
| `F160g` | `rep` | 265 | 179.75 | +0.92 [−5.2, +7.0] | 5 / 6 | 250.92 | 39.42 | not measurable |

Decision: no arm passes, so no replication and no change to the final system; `F160n3` and `F160ctx` were not run.
Reading (facts): the gate branch on overlapping windows improves the detector's own top interval, mostly on short
events and start times, but the re-ranker already recovers those hits from the existing pool; on non-overlapping windows
only R1@0.5 and top-10 rise.
