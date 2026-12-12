# Experimental design for the v1 study

> Archived v1 study. See the [current frozen KAIST protocol](../../README.md#current-pipeline) for the paired validation design. The v1 scores below belong to the earlier pipeline.

Everything below is decided on the development-validation split only. The development-test split is scored only for a
locked configuration (see RESULTS.md for how often and with which systems).

## Data

| Split | Queries | Used for |
|---|---:|---|
| CASTELLA development-train | 2,182 (2,069 with candidates from every detector) | training detectors and the re-ranker |
| CASTELLA development-validation | 352 queries, 178 recordings, 973 reference intervals (341 queries with every detector) | model selection, all ablations |
| CASTELLA development-test | 1,347 (1,333 with audio for every detector; 14 queries whose WAV is missing fall back to the KAIST-only re-ranker) | final numbers only |
| Clotho-Moment (synthetic) | — | pre-training of our KAIST-recipe detectors (the detectors are then fine-tuned on CASTELLA) |

Reference intervals are in whole seconds; a query may have several reference intervals.

## Metrics

- **R1@0.7** (official): share of queries whose top-ranked interval reaches IoU ≥ 0.7 with any reference interval.
  On validation we report it as a count of queries out of 341 ("first hits").
- **R1@0.5**: the same with IoU ≥ 0.5.
- **Top-10 coverage**: queries with at least one of the ten output intervals at IoU ≥ 0.7 — an upper bound for re-ranking.
- **mAP**: the official DCASE / QVHighlights mean average precision over IoU thresholds 0.5:0.05:0.95 on the ten ranked intervals.
- **Pool coverage**: queries where any candidate in the pool reaches IoU ≥ 0.7 — an upper bound for the re-ranker.

## Systems

- **KAIST System 3, released rule**: the released checkpoint's ten refined slots plus its saliency proposals, ordered by
  the authors' scores (K = orange only, G = orange + green, the authors' fusion).
- **RRM (previous final system)**: pool = KAIST orange + green + overlapping-window detector + 2-second-window detector
  (all detectors BiMamba); the re-ranker reads the KAIST-recipe fold memory and the overlapping-window fold memory
  (4 segments each), the text, 5 box / score numbers and 6 CLAP / novelty numbers; pointwise IoU regression;
  exact de-duplication of the output.
- **Final system (`RRM_noW`)**: RRM without the 2-second-window detector's candidates (pool = KAIST orange + green +
  overlapping-window detector); everything else identical. Chosen by the detector-window study below.

## Protocol

- Every re-ranker configuration is trained with 12 seeds (2023, 42, 17, 7, 99, 123, 11, 13, 19, 29, 31, 37),
  20 epochs, AdamW lr 1e-4, batch 32, d = 128, 1 layer; the epoch with the best validation R1@0.7 is kept.
- **Cross-fitting.** The training recordings are split into 4 folds. For each detector family 4 fold models are trained,
  each without one fold. A training query's memory comes from the fold model that never saw its recording; at validation
  the re-ranker is applied with each of the 4 fold memories and the 4 scores are averaged.
- **Paired comparison.** Two configurations are compared on the same 341 queries, seed by seed. The uncertainty is a
  bootstrap over recordings (queries of one recording are resampled together), 5,000 resamples.
- **Decision rule (fixed before looking at results).** A change counts only if it moves the mean number of first hits
  by at least 3 queries (≈ 0.9 points of R1@0.7) **and** at least 8 of the 12 seeds move the same way.
  For an ablation: removing a piece "hurts" when the system loses ≥ 3 with ≥ 8/12 seeds lower; "helps" when it gains
  ≥ 3 with ≥ 8/12 seeds higher; otherwise the piece's effect is "not measurable".

## Questions and arms

Every ablation arm of the two blocks is RRM with exactly one thing removed or replaced (the blocks were run before the
window study changed the final system).

### Block 1 — several detectors on the input side

| Arm | Change | Question |
|---|---|---|
| `noW` | drop the 2-second-window detector's candidates | does the 2 s window add candidates the re-ranker can use? |
| `noR` | drop the overlapping-window detector's candidates | same for the overlapping window |
| `noRW` | drop both (KAIST pool only) | the value of adding our own detectors at all |
| `noG` | drop KAIST's saliency proposals | the value of the saliency path |
| `noO` | drop KAIST's refined slots | the value of the DETR path |
| `kmem` | read only the KAIST-recipe fold memory (4 segments instead of 8) | does a second detector's memory help the re-ranker? |

### Detector-window study (after the two blocks)

Question: which audio windows should our detectors use, and are RRM's two (1 s overlapping and 2 s) needed?

- Candidates: six BiMamba detectors trained with one command, differing only in the M2D-CLAP window / hop —
  K 1 s / 1 s, R 1 s / 0.5 s, W 2 s / 1 s (the three existing ones), H 0.5 s / 0.5 s, V 2 s / 0.5 s, F 4 s / 1 s (new).
- Fixed in every arm: KAIST orange + green in the pool; RRM's two fold memories; the re-ranker; 12 seeds; validation only.
- One superset pool holds all six detectors' candidates; an arm keeps KAIST + a subset (checked: the subset {R, W} equals
  RRM's input file for file).
- Forward selection from the KAIST pool: each step adds every remaining detector in a separate arm and keeps the best one
  that passes the decision rule; it stops when none passes. Then each member is removed in turn; a member whose removal
  does not hurt by the rule would be dropped.
- Switch rule: the selected set replaces RRM if it beats RRM by the rule, or if it is not distinguishable from RRM and
  uses fewer detectors. Only a switch leads to a test run. All arms are reported; the search is noted as optimistic.

### Checks on the final system (after the window study)

Fixed before the runs; every arm starts from `RRM_noW`'s input; 12 seeds; validation only; same decision rule.

- Ablations repeated on `RRM_noW`: the arms of the two blocks (`noR`, `noO`, `noG`, `kmem`, `list`, `notext`, `noset`,
  `nop`, `nosem`, `inside`, `noxf`) and three new ones: `rmem` (overlapping-window fold memory only), `nosrc` (candidate
  source label set to zero), `notextsem` (no text cross-attention and no 6 numbers). Parts the proposal designed stay
  unless removing them is better by the rule; the analysis is reported either way.
- Epoch selection: per-epoch hits of `RRM_noW`; the epoch is picked on half of the validation recordings and counted on
  the other half, compared with the best epoch on all of validation.
- Detector seed: R (1 s overlapping) and H (0.5 s) each with two more detector seeds; switch to H only if the pooled
  difference is ≥ +3 with ≥ 8/12 seeds up and H is higher for at least 2 of the 3 detector seeds.
- Candidates per detector: top 3 or top 5 instead of 10; change only if fewer is better.
- Cross-fitted training candidates: the overlapping-window detector's training candidates from the fold model that did
  not see the recording; change only if better.
- Outside range on `RRM_noW` (`reranker/outer_hp.py`): the outside segments of both memory families read 5 s (`o5`) or
  20 s (`o20`) on each side instead of 10 s, or are masked (`noout`, which is also the ablation of the outside segment).
  Check before writing: range 10 reproduces `RRM_noW`'s input exactly. Rule: change 10 s only if an arm is better.
- The proposal's hyper-parameters on `RRM_noW` (`reranker/hp_now.py`): edge half-width 1 s / 4 s (`w1`, `w4`), M2D-CLAP
  frames instead of detector memory (`m2d`) or both concatenated (`both`), width 64 / 256 (`d64`, `d256`), 2 layers
  (`l2`). Check: every input equals `RRM_noW`'s except the segments. Rule: change a setting only if an arm is better;
  otherwise keep detector memory, w = 2, d = 128, 1 layer.

### Block 2 — the re-ranker

| Arm | Change | Question |
|---|---|---|
| untrained | order the same pool by each detector's own score | does a learned ranking beat the detectors' scores? |
| `list` | listwise (softmax over the query's candidates) instead of pointwise IoU regression | which loss |
| `notext` | no cross-attention to the text tokens | does reading the text help beyond the detectors' scores? |
| `noset` | no self-attention between candidates | does comparing candidates help? |
| `nop` | the detectors' scores are not given to the re-ranker | how much does it lean on them? |
| `nosem` | no 6 CLAP / novelty numbers | value of the explicit text–audio similarity and boundary-change numbers |
| `inside` | only the "inside" segment of each memory (edges and outside masked) | does seeing the edges and the context matter? |
| `noxf` | memories from detectors trained on all training recordings instead of cross-fitted folds | does cross-fitting matter? |
| no dedup | keep identical intervals in the output | effect on top-10 and mAP (R1 is unchanged by construction) |

### The 160 ms fine features (proposal modification 2)

Run earlier, on the KAIST detector alone (all with BiMamba); each compared with the same setup at 1 s resolution:
an ideal "pick the boundary" set-up for the re-ranker; gated fine tokens added to the KAIST input (frozen and
fine-tuned); the fine-tuned detector's candidates fed to the re-ranker (proposal's E3); and a probe of how well 160 ms, 0.5 s and 1 s M2D-CLAP vectors separate inside from outside
near exact boundaries (CASTELLA and Clotho-Moment).

Re-test on our own detectors (fixed before the runs; `reranker/fine160_queue.py`). The earlier runs had unfavourable
conditions (KAIST already trained, half the training queries, a simplified gate, non-overlapping windows), so the branch
was re-tested with the final system's detector command (overlapping-window detector, seed 2023, 200 epochs, all 2,069
training queries):

- Columns (`features/fine_extract.py`): each overlapping 1 s window encoded by M2D-CLAP; its patch tokens averaged over
  frequency and mapped by the CLAP projection → 7 vectors of about 160 ms, L2-normalised.
- Arm A (`C160`): the centre column of every window replaces the 1 s vector as the detector input.
- Arm B (`detector/fine160_branch.py`): per-column gate w_j = sigmoid(MLP([f_j; c; q])) with f_j the column, c the window's
  1 s vector, q the text vector; g = mean_j w_j (W_v f_j + p_j); the window vector becomes c + W_p g with W_p
  zero-initialised, so epoch 0 equals the plain detector. Variants: hidden 128 (`F160g`), 64 (`F160h64`), 256
  (`F160h256`), softmax scoring instead of the gate (`F160soft`). `F160n3` (7 columns pooled to 3) and `F160ctx` (the
  neighbouring windows' columns too) were deferred after the system-level result and not run.
- Self-check: the plain command and the branch switched off (`strip`) give identical epoch 1–2 metrics and validation
  predictions.
- Detector level: first hits, R1@0.5, top-10, short events (all references ≤ 3 s) and boundary errors, compared with the
  range of the plain detector over three seeds (2023, 42, 17). Best arm B by first hits, then top-10.
- System level, for A and the best B: `add` (its 10 candidates added to the final pool as a fourth source) and `rep` (it
  replaces the overlapping-window detector's candidates); 12 re-ranker seeds each, paired with `RRM_noW`. Replication
  with two more detector seeds only for an arm that passes the rule.
- Non-overlapping host (`reranker/fine160_nov.py`, fixed before the run): the same branch (gate, hidden 128) on the
  KAIST-recipe detector (1 s windows, 1 s hop, exp G1). Self-check as above. Go to the system level only if the
  detector's first hits rise by at least 6.
