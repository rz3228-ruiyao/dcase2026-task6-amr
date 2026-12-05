"""RR3p6sem (pool6sem) vs RR3sem on validation, seeds 2023 / 42 / 17 / 7 / 99 / 123 (CPU). Pre-registered 11/29.
Also: pool cover, top-10, and mAP before / after exact dedup (report 18 rule) for both. Output: RUN/analysis/pool6_compare.json
"""
import json

import numpy as np
import torch

from common import RUN, digest, evaluate
from sem2_check import S, paired, peak, per


def dedup(it, s):
    order = sorted(range(len(s)), key=lambda i: -s[i]); seen, keep = set(), []
    for i in order:
        k = (float(it["boxes"][i][0]), float(it["boxes"][i][1]))
        if k not in seen:
            seen.add(k); keep.append(i)
    keep.sort()
    return dict(it, boxes=[it["boxes"][i] for i in keep], source=it["source"][torch.tensor(keep)]), [s[i] for i in keep]


def metrics(name, pool):
    items = torch.load(RUN / "inputs" / f"{pool}_val.pt", weights_only=False)
    rows = []
    for s in S:
        v = json.loads((RUN / "runs" / f"{name}_s{s}" / "val_scores.json").read_text(encoding="utf8"))
        sc = dict(zip(v["qids"], v["scores"])); scores = [sc[it["qid"]] for it in items]
        a, _ = evaluate(items, scores, with_map=True)
        dd = [dedup(it, x) for it, x in zip(items, scores)]
        b, _ = evaluate([d[0] for d in dd], [d[1] for d in dd], with_map=True)
        rows.append(dict(first=a["first"], top10=a["top10"], mAP=a["mAP"], top10_dedup=b["top10"], mAP_dedup=b["mAP"], cover=a["pool_cover"]))
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]} | dict(per_seed=rows)


def main():
    res = dict(code_sha256=digest(__file__), seeds=S)
    ref, new = per("RR3sem"), per("RR3p6sem")
    res["RR3sem"] = metrics("RR3sem", "pool3sem") | dict(curve_peak=peak("RR3sem"))
    res["RR3p6sem"] = metrics("RR3p6sem", "pool6sem") | dict(curve_peak=peak("RR3p6sem"))
    res["RR3p6sem"]["vs_RR3sem"] = paired(new, ref)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (RUN / "analysis" / "pool6_compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
