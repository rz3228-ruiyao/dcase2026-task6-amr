"""Compare RRpoint on Route 1 candidates (G, fine-token detector) with the control detector (C), val 338 only (CPU).

Reads runs/rerank_v2/runs/R1RR_{G,C}{DS}_s{RS}/ and inputs/route1_{TAG}_manifest.json.
Reports: detector-only first / top-10 / pool cover per detector; re-ranker first per run; arm means; per detector seed
G - C (mean over the 3 re-ranker seeds); and a recording-clustered bootstrap (5,000, seed 62026) of the mean over all
9 + 9 runs of the per-query hit difference.
"""
import json
from collections import defaultdict

import numpy as np

from common import RUN, lines

DS, RS = (2023, 42, 17), (2023, 42, 17)


def main():
    det = {}
    for arm in "GC":
        for d in DS:
            m = json.loads((RUN / "inputs" / f"route1_{arm}{d}_manifest.json").read_text(encoding="utf8"))
            det[arm, d] = m["splits"]["val"]
    first, per = {}, {}
    for arm in "GC":
        for d in DS:
            for r in RS:
                run = RUN / "runs" / f"R1RR_{arm}{d}_s{r}"
                s = json.loads((run / "summary.json").read_text(encoding="utf8"))
                first[arm, d, r] = (s["val"]["first"], s["best_epoch"], s["val"]["top10"])
                per[arm, d, r] = {x["qid"]: (x["vid"], x["first"]) for x in lines(run / "val_per_query.jsonl")}
    print("detector only (val): first / top10 / pool cover")
    for d in DS:
        g, c = det["G", d], det["C", d]
        print(f"  seed {d}: G {g['decoder_first']}/{g['decoder_top10']}/{g['pool_cover']}"
              f"  C {c['decoder_first']}/{c['decoder_top10']}/{c['pool_cover']}")
    print("re-ranker first (best epoch) per detector seed x re-ranker seed")
    for d in DS:
        row = [f"{first['G', d, r][0]}v{first['C', d, r][0]}" for r in RS]
        dg = np.mean([first["G", d, r][0] for r in RS]); dc = np.mean([first["C", d, r][0] for r in RS])
        print(f"  det {d}: " + "  ".join(row) + f"  | mean G {dg:.2f} C {dc:.2f} diff {dg - dc:+.2f}")
    mg = np.mean([v[0] for k, v in first.items() if k[0] == "G"])
    mc = np.mean([v[0] for k, v in first.items() if k[0] == "C"])
    print(f"arm mean over 9 runs: G {mg:.2f}  C {mc:.2f}  diff {mg - mc:+.2f}")
    qids = sorted(per["G", DS[0], RS[0]])
    vids = {q: per["G", DS[0], RS[0]][q][0] for q in qids}
    diff = np.array([np.mean([per["G", d, r][q][1] for d in DS for r in RS]) -
                     np.mean([per["C", d, r][q][1] for d in DS for r in RS]) for q in qids])
    groups = defaultdict(list)
    for i, q in enumerate(qids):
        groups[vids[q]].append(i)
    keys = sorted(groups)
    sums = np.array([diff[groups[k]].sum() for k in keys])
    rng = np.random.default_rng(62026)
    boot = [sums[rng.integers(0, len(keys), len(keys))].sum() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"per-query diff summed (hits): {diff.sum():+.2f}  95% recording bootstrap [{lo:+.2f}, {hi:+.2f}]  n={len(qids)} rec={len(keys)}")


if __name__ == "__main__":
    main()
