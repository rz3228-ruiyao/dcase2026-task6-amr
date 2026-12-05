# Results

Validation numbers are counts of queries (out of 341 unless stated) averaged over 12 re-ranker seeds; brackets are 95%
recording-bootstrap intervals of the paired difference. See EXPERIMENTS.md for the protocol and decision rule.

## Final system

Validation, 341 queries. "First" = queries whose top-ranked interval has IoU ≥ 0.7 with a reference (R1@0.7 × 341);
"R1@0.5" likewise at IoU ≥ 0.5; "top-10" = queries with any of the ten outputs at IoU ≥ 0.7; mAP = official
`mAP@[0.5:0.95]`. Source: `analysis/bm.json` (SHA-256 prefix `da7f4a55`, written by `reranker/bm_check.py`).

| System | First | R1@0.7 (%) | R1@0.5 (queries) | Top-10 | mAP |
|---|---:|---:|---:|---:|---:|
| KAIST System 3, released rule K (orange only) | 115 | 33.7 | 173 | 205 | 29.03 |
| KAIST System 3, released rule G (orange + green, authors' fusion) | 118 | 34.6 | 180 | 231 | 31.42 |
| Our 4-detector pool ranked by the detectors' own scores (no re-ranker) | 137 | 40.2 | 193 | 246 | 35.01 |
| **Final system RRM** (mean of 12 seeds) | **177.0** | **51.9** | 218.6 | 251.6 | 39.85 |

- Per seed (2023, 42, 17, 7, 99, 123, 11, 13, 19, 29, 31, 37): 175, 180, 177, 178, 177, 176, 177, 176, 179, 175, 177, 177.
  Best epochs: 3, 19, 5, 6, 6, 7, 12, 3, 5, 4, 9, 3.
- Pool coverage: 272 of 341 queries have at least one candidate with IoU ≥ 0.7 (upper bound for "first");
  34.4 candidates per query on average.
- Without the exact de-duplication of the output: first 177.0, top-10 247.7, mAP 38.00.

### Test set (development-test split, 1,347 queries; evaluated once, configuration fixed on validation)

Source: `final/bm_final_report.json` (SHA-256 prefix `26120ac1`, written by `reranker/bm_final.py`, code prefix `a00d7512`).
The three test models (`FINAL_RRM_s{2023,42,17}`, `train_xm.py --final`) reproduce the validation runs' best epoch and
validation first hits (checked by the script). 14 of the 1,347 queries have no audio for our features; for those the
output of a re-ranker trained on the KAIST candidates only (same seed) is used. Nothing was selected on test.

| System | First (of 1,347) | R1@0.7 (%) | Top-10 | mAP |
|---|---:|---:|---:|---:|
| KAIST System 3, released rule G (orange + green, authors' fusion) | 445 | 33.0 | 820 | 28.88 |
| Re-ranker on the KAIST candidates only (mean of 3 seeds) | 524.3 | 38.9 | 837.0 | 30.74 |
| **Final system RRM** (mean of 3 seeds) | **585.0** | **43.4** | 935.7 | 33.83 |

- Per seed (2023, 42, 17): first 585, 584, 586; mAP 34.00, 33.48, 34.02; top-10 936, 933, 938.
- Pool coverage on test: 1,023 of 1,347 queries have a candidate with IoU ≥ 0.7.
- Secondary count (older protocol: RRM only on the 1,185 queries of the first frozen test cache, the KAIST-only
  re-ranker on the other 162): first 573.3, R1@0.7 42.6%, top-10 915.0, mAP 33.15.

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
| 160 ms tokens added to the local refinement head (first hits, best epoch) | 121 | 121 | no change |
| 2 Hz instead of 1 Hz local refinement head (first hits, best epoch) | 114 | 114 | no change (2 fixed, 2 broken) |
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
