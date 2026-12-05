"""pool3 with one of our two candidate routes taken from another detector (CPU). Pre-registered 11/30 (shared notes, "每一路检测器
比 BiGRU / BiMamba"). Same construction as pool3.py: base = pool3ctl (KAIST orange + green, same queries), then 10 boxes of R
(source 2) and 10 of W (source 3) in native integer seconds and rank order, each read from the KAIST memory with
build.segments(w = 2.0); IoU = max over the GT windows. Exactly one route comes from --det (cache --cache); the other from the
detector full model (R2023 / W2023), as in pool3.
Checks: --check rebuilds pool3 with --route R --det R2023 from the detector cache and asserts it equals pool3 for every split (boxes,
score, source, segs, segmask, iou, extra keys); a real build asserts the queries equal pool3's and every non-swapped candidate equals
pool3's.
Usage: swap.py --route R|W --det NAME --cache DIR --out POOL | swap.py --check
Output: RUN/inputs/POOL_{train,val,test}.pt + POOL_manifest.json
"""
import os
import argparse
import json

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, hit, iou, lines

FV = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/full_version/cache"
SRC = {"R": 2, "W": 3}
TENS = ("score", "source", "segs", "segmask", "iou")


def build(split, det):
    """det: {"R": path to native jsonl, "W": path}."""
    ctl = torch.load(RUN / "inputs" / f"pool3ctl_{split}.pt", weights_only=False)
    nat = {r: {x["qid"]: x for x in lines(p)} for r, p in det.items()}
    index = {r["qid"]: r for r in lines(ARCHIVES[split] / "index.jsonl")}
    out = []
    for it in ctl:
        with np.load(ARCHIVES[split] / index[it["qid"]]["file"]) as b:
            memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
        boxes, scores, sources = [], [], []
        for r in ("R", "W"):
            x = nat[r][it["qid"]]
            assert x["vid"] == it["vid"] and len(x["pred_relevant_windows"]) == 10, (r, it["qid"])
            for s, e, p in x["pred_relevant_windows"]:
                boxes.append([int(s), int(e)]); scores.append(float(p)); sources.append(SRC[r])
        segs, masks = zip(*(segments(memory, bx, it["duration"], 2.0) for bx in boxes))
        out.append(dict(it, boxes=it["boxes"] + boxes,
                        score=torch.cat([it["score"], torch.tensor(scores, dtype=it["score"].dtype)]),
                        source=torch.cat([it["source"], torch.tensor(sources, dtype=it["source"].dtype)]),
                        segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                        segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                        iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in boxes],
                                                               dtype=it["iou"].dtype)])))
    return out


def same(a, b, keep=None):
    """a, b: items; keep: candidate indices to compare (None = all, and the whole item)."""
    assert a["qid"] == b["qid"] and set(a) == set(b), a["qid"]
    idx = range(len(a["boxes"])) if keep is None else keep
    assert [a["boxes"][i] for i in idx] == [b["boxes"][i] for i in idx], a["qid"]
    for k in TENS:
        assert torch.equal(a[k][list(idx)], b[k][list(idx)]), (a["qid"], k)
    if keep is None:
        assert len(a["boxes"]) == len(b["boxes"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=SRC); ap.add_argument("--det"); ap.add_argument("--cache"); ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        for split in ("train", "val", "test"):
            new = build(split, {"R": f"{FV}/R2023_{split}_native.jsonl", "W": f"{FV}/W2023_{split}_native.jsonl"})
            ref = torch.load(RUN / "inputs" / f"pool3_{split}.pt", weights_only=False)
            assert len(new) == len(ref)
            for x, y in zip(new, ref):
                same(x, y)
            print("check ok", split, len(new), flush=True)
        return
    man = dict(code_sha256=digest(__file__), route=a.route, det=a.det, cache=a.cache, splits={},
               seal=json.loads(open(f"{a.cache}/{a.det}_seal.json", encoding="utf8").read()).get("epoch"))
    for split in ("train", "val", "test"):
        det = {r: f"{FV}/{r}2023_{split}_native.jsonl" for r in SRC}
        det[a.route] = f"{a.cache}/{a.det}_{split}_native.jsonl"
        new = build(split, det)
        ref = torch.load(RUN / "inputs" / f"pool3_{split}.pt", weights_only=False)
        assert [x["qid"] for x in new] == [y["qid"] for y in ref]
        for x, y in zip(new, ref):
            keep = [i for i in range(len(y["boxes"])) if int(y["source"][i]) != SRC[a.route]]
            assert keep == [i for i in range(len(x["boxes"])) if int(x["source"][i]) != SRC[a.route]]
            same(x, y, keep)
        path = RUN / "inputs" / f"{a.out}_{split}.pt"
        torch.save(new, path)
        info = dict(n=len(new), mean_pool=sum(len(x["boxes"]) for x in new) / len(new), sha256=digest(path))
        if split != "test":
            sel = lambda x: [i for i in range(len(x["boxes"])) if int(x["source"][i]) == SRC[a.route]]
            info["pool_cover"] = sum(any(hit(b, x["windows"]) for b in x["boxes"]) for x in new)
            info["route_top1"] = sum(hit(x["boxes"][sel(x)[0]], x["windows"]) for x in new)
            info["route_cover"] = sum(any(hit(x["boxes"][i], x["windows"]) for i in sel(x)) for x in new)
        man["splits"][split] = info
        print(split, json.dumps(info), flush=True)
    (RUN / "inputs" / f"{a.out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
