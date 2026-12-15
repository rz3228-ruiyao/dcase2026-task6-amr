# Results by report section

The CSV files contain unrounded percentages and per-run counts. Gains use the difference before rounding. R1 and R10 use IoU ≥ 0.7. Coverage checks the full candidate list. Conditional R1 uses only queries with a correct candidate.

| Report | Files | What to read |
|---|---|---|
| Table 1 | [cohorts.csv](cohorts.csv) | The `audio_` fields give usable recordings, hours and queries. The full development test includes 14 queries with baseline fallback. |
| Table 2 | [Training settings](../../experiments.md) and [detector_checkpoints.csv](detector_checkpoints.csv) | Epoch limits, batch sizes, learning rates, seeds and selected checkpoints |
| Tables 3–5 | [summary.csv](summary.csv) and [contrasts.csv](contrasts.csv) | Fixed-hop gating, refinement scales, repeated 1 Hz features and reranking half-widths |
| Tables 6–7 | [summary.csv](summary.csv) and [runs.csv](runs.csv) | Eight validation systems and the full development-test comparison |
| Tables 8–10 and Section 4.6 | [discussion.csv](discussion.csv) and [contrasts.csv](contrasts.csv) | Query counts, gains, losses, two reranking ablations and recording-level confidence intervals |

`KAIST` is the released System 3 checkpoint with Saliency Reuse. `Gate` is the retrained 0.5 s hop detector with feature gating. To isolate gating, compare the on and off settings at a fixed hop. The comparison against KAIST includes the change in training and hop.

Each run has equal weight. The three gated checkpoints share the same 12 downstream seeds. The 3 × 12 results are paired combinations. The confidence intervals use 5,000 paired bootstrap draws over recordings, keeping all queries from each recording together.

In Table 10, read `net_hits` in the two “Switch detector” comparisons. The last row of the discussion file describes a different comparison. Across 12 seeds, refinement alone corrected 241 baseline errors. Reranking alone corrected 142 of those same query–seed cases (58.9%, or 11.83 per seed). This counts overlapping corrections and does not require the methods to select the same interval.

## Verification

Run these commands from the repository root with Python 3.11 and NumPy. The first checks all six CSV files against [anonymized outcomes](evidence.json). The second writes a separate copy.

```sh
python tools/report_tables.py --check
python tools/report_tables.py --out runs/report-replay
```

The optional archive export needs the original experiment directory, data root, released checkpoint and KAIST evaluation dependencies. It reads previously saved predictions and verifies their provenance. See [experiment notes](../../experiments.md) for external inputs.

```sh
python tools/report_evidence.py --archive /path/to/task6_seedcheck --data /path/to/data --released /path/to/system3_seed2023.pth --out runs/report-replay/evidence.json
python tools/report_tables.py --input runs/report-replay/evidence.json --check
```
