"""Three-detector pool for RRpoint (CPU only): KAIST orange + green (the RRpoint pool) + detector R2023 + W2023.

R2023 = overlapping-window detector (1 s window, 0.5 s hop), W2023 = 2 s window detector, each at its
validation-selected epoch (full_version/cache/*_seal.json); their 10 exported boxes per query (native integer
seconds, rank order, exported score rounded to 4 decimals) come from full_version/cache/{R,W}2023_{split}_native.jsonl.
Only queries covered by all sources are kept (the detector cohort: train 2,069 / val 341 / test 1,185).
Every added box is read from the same KAIST encoder memory with the same 4 segments as build.py memory w=2.0, so
the re-ranker sees one feature space; the source id tells which detector proposed it (0 KAIST, 1 green, 2 R, 3 W).
No deduplication: a box proposed by several detectors appears once per detector, as orange and green already do.
Outputs (same queries in both):
  pool3_{split}.pt      KAIST + green + R + W
  pool3ctl_{split}.pt   KAIST + green only (control on the same queries)
Nothing label-based is reported for test.
Usage: pool3.py [--limit N]   (--limit: smoke test, writes *_lim{N}_*)
"""
import os
import argparse
import json

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, hit, iou, lines

FV = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/full_version/cache"
DETECTORS = (("R2023", 2), ("W2023", 3))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    tag = f"_lim{a.limit}" if a.limit else ""
    manifest = dict(code_sha256=digest(__file__), detectors={}, splits={})
    for name, _ in DETECTORS:
        manifest["detectors"][name] = json.loads(open(f"{FV}/{name}_seal.json", encoding="utf8").read())["epoch"]
    for split in ("train", "val", "test"):
        base = torch.load(RUN / "inputs" / f"memory_w2.0_{split}.pt", weights_only=False)
        det = {n: {r["qid"]: r for r in lines(f"{FV}/{n}_{split}_native.jsonl")} for n, _ in DETECTORS}
        keep = [it for it in base if all(it["qid"] in d for d in det.values())]
        if a.limit:
            keep = keep[:a.limit]
        index = {r["qid"]: r for r in lines(ARCHIVES[split] / "index.jsonl")}
        full, ctl = [], []
        cover = dict(ctl=0, pool3=0)
        for it in keep:
            with np.load(ARCHIVES[split] / index[it["qid"]]["file"]) as b:
                memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
            boxes, scores, sources = [], [], []
            for n, src in DETECTORS:
                r = det[n][it["qid"]]
                assert r["vid"] == it["vid"] and len(r["pred_relevant_windows"]) == 10
                for s, e, p in r["pred_relevant_windows"]:
                    boxes.append([int(s), int(e)]); scores.append(float(p)); sources.append(src)
            segs, masks = zip(*(segments(memory, bx, it["duration"], 2.0) for bx in boxes))
            new = dict(it, boxes=it["boxes"] + boxes,
                       score=torch.cat([it["score"], torch.tensor(scores, dtype=it["score"].dtype)]),
                       source=torch.cat([it["source"], torch.tensor(sources, dtype=it["source"].dtype)]),
                       segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                       segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                       iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in boxes],
                                                              dtype=it["iou"].dtype)]))
            full.append(new); ctl.append(it)
            cover["ctl"] += any(hit(bx, it["windows"]) for bx in it["boxes"])
            cover["pool3"] += any(hit(bx, it["windows"]) for bx in new["boxes"])
        info = {}
        for name, data in (("pool3", full), ("pool3ctl", ctl)):
            path = RUN / "inputs" / f"{name}{tag}_{split}.pt"
            torch.save(data, path)
            info[name] = dict(n=len(data), mean_pool=sum(len(x["boxes"]) for x in data) / len(data), sha256=digest(path))
            if split != "test":
                info[name]["pool_cover"] = cover["ctl" if name == "pool3ctl" else "pool3"]
        manifest["splits"][split] = info
        print(split, json.dumps(info), flush=True)
    (RUN / "inputs" / f"pool3{tag}_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
