"""Test inputs over 1,333 queries for the all-BiMamba final system RRM (CPU). Pre-registered 12/05 (shared notes, "RRM 测试集评测（第
六次看测试集）"); user: "验证跑完后评一次".
Exactly fullpool.py (the fifth look) with our routes and the second memory family switched to BiMamba:
  R / W candidates   rerank_v2/xfit/full_test_cache/{RM2023,WM2023}_test_native.jsonl   (xfit_fulltest.py; 1,185 part reproduces the cache)
  fold memories      rerank_v2/xfit/full_test_cache/K2023f{k}_test.pt (stride 1, existing) and RM2023f{k}_test.pt (stride 2)
  6 sem scalars      fullpool.sem (overlay audio tree, text features)
Outputs (RUN/inputs): pool3MF_test, pool3MsemF_test, pool3MsemkrmxmF_test_v0-3 (+ _test = link to v0); train / val (and val_v0-3)
hard-linked to pool3M / pool3Msem / pool3Msemkrmxm so train_xm.py --final reads them unchanged.
Check: restricted to the 1,185 cohort, every new test file equals the existing pool3M* test file exactly; official query order.
Usage: bm_fullpool.py
"""
import json

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, iou, lines
from fullpool import INP, XFT, fold, link, save, sem

DET = (("RM2023", 2), ("WM2023", 3))


def pool_test():
    base = torch.load(INP / "memory_w2.0_test.pt", weights_only=False)
    det = {n: {r["qid"]: r for r in lines(XFT / f"{n}_test_native.jsonl")} for n, _ in DET}
    index = {r["qid"]: r for r in lines(ARCHIVES["test"] / "index.jsonl")}
    out = []
    for it in base:
        if not all(it["qid"] in d for d in det.values()):
            continue
        with np.load(ARCHIVES["test"] / index[it["qid"]]["file"]) as b:
            memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
        boxes, scores, sources = [], [], []
        for n, src in DET:
            r = det[n][it["qid"]]
            assert r["vid"] == it["vid"] and len(r["pred_relevant_windows"]) == 10
            for s, e, p in r["pred_relevant_windows"]:
                boxes.append([int(s), int(e)]); scores.append(float(p)); sources.append(src)
        segs, masks = zip(*(segments(memory, bx, it["duration"], 2.0) for bx in boxes))
        out.append(dict(it, boxes=it["boxes"] + boxes,
                        score=torch.cat([it["score"], torch.tensor(scores, dtype=it["score"].dtype)]),
                        source=torch.cat([it["source"], torch.tensor(sources, dtype=it["source"].dtype)]),
                        segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                        segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                        iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in boxes], dtype=it["iou"].dtype)])))
    return out


def main():
    man = dict(code_sha256=digest(__file__), files={}, links={})
    p = pool_test()
    official = [r["qid"] for r in lines(ARCHIVES["test"] / "index.jsonl")]
    assert [x["qid"] for x in p] == [q for q in official if q in {x["qid"] for x in p}] and len(p) == 1333, len(p)
    save(p, "pool3MF_test", man, "pool3M_test")
    ps = sem(p); del p
    save(ps, "pool3MsemF_test", man, "pool3Msem_test")
    for k in range(4):
        kx = fold(ps, "K2023f", k, 1)
        rx = fold(ps, "RM2023f", k, 2)
        assert all(a["boxes"] == b["boxes"] and torch.equal(a["segmask"], b["segmask"]) for a, b in zip(kx, rx))
        krx = [dict(a, segs=torch.cat([a["segs"], b["segs"]], 1), segmask=torch.cat([a["segmask"], b["segmask"]], 1)) for a, b in zip(kx, rx)]
        del kx, rx
        save(krx, f"pool3MsemkrmxmF_test_v{k}", man, f"pool3Msemkrmxm_test_v{k}")
        del krx
    for new, old in (("pool3MF", "pool3M"), ("pool3MsemF", "pool3Msem"), ("pool3MsemkrmxmF", "pool3Msemkrmxm")):
        for sp in ("train", "val"):
            link(f"{old}_{sp}", f"{new}_{sp}", man)
        if new == "pool3MsemkrmxmF":
            for k in range(4):
                link(f"{old}_val_v{k}", f"{new}_val_v{k}", man)
            link(f"{new}_test_v0", f"{new}_test", man)
    (INP / "pool3MsemkrmxmF_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
