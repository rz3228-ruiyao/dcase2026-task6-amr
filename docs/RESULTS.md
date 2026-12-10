# Results

Validation numbers are counts of queries (out of 341 unless stated) averaged over 12 re-ranker seeds; brackets are 95%
recording-bootstrap intervals of the paired difference. See EXPERIMENTS.md for the protocol and decision rule.

## Final system

The final system is **RRM without the 2-second-window detector** (`RRM_noW`): pool = KAIST orange + green + the
overlapping-window detector; everything else as RRM (both fold memories, the same re-ranker). It replaced RRM after the
detector-window study below, by the rule fixed before that study. RRM (with the 2-second-window detector as well) is
kept in the tables as the previous final system; the two ablation blocks and the hyper-parameter arms were run on RRM.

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
- The development-test split was scored seven times over the project (earlier systems included), always for a
  configuration fixed beforehand; `RRM_noW` was chosen on validation by a step-wise search, so its validation number is
  optimistic.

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
