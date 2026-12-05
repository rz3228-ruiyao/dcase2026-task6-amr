"""Edge variants around the stage-1 top candidates (方向 1, CPU only).

A frozen stage-1 re-ranker (default RRpoint_s{SEED}) scores the base pool of every split without labels. Around its
top K candidates we add every box whose start and end each move by -R..+R whole seconds (clipped to the recording,
start < end), skipping boxes already in the pool. Variants get source 2, inherit the parent's raw score, and are read
from the same encoder memory with the same 4 segments (or 7 with TAG prof). Labels are used only for the IoU target
and the reported coverage.
Usage: variants.py SEED [--stage1 RRpoint] [--k 3] [--r 2] [--base memory_w2.0] [--family]
  --family: pool = stage-1 winner + its variants (k=1); the second stage only chooses the edges.
Output: RUN/inputs/{base}_bv{SEED}_{split}.pt (or _fam{SEED}) and _manifest.json
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, hit, iou, lines, top10
from train import ReRanker, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--stage1", default="RRpoint"); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--r", type=int, default=2); ap.add_argument("--base", default="memory_w2.0")
    ap.add_argument("--family", action="store_true",
                    help="locate first, then pick edges: the pool becomes the stage-1 winner plus its own variants only")
    ap.add_argument("--splits", default="train,val,test")
    a = ap.parse_args()
    if a.family:
        a.k = 1
    run = RUN / "runs" / f"{a.stage1}_s{a.seed}"
    cfg = json.loads((run / "config.json").read_text(encoding="utf8"))
    assert cfg.get("inputs") in (None, a.base) and f"{cfg['feature']}_w{cfg['w']}" == a.base, cfg
    profile = a.base.endswith("_prof")
    name = f"{a.base}_{'fam' if a.family else 'bv'}{a.seed}"
    manifest = dict(stage1=str(run), stage1_weights=digest(run / "best.pth"), k=a.k, r=a.r, base=a.base,
                    family=a.family, splits={})
    for split in a.splits.split(","):
        items = torch.load(RUN / "inputs" / f"{a.base}_{split}.pt", weights_only=False)
        model = ReRanker(items[0]["segs"].shape[-1], cfg["d"], cfg["layers"], not cfg["no_text"], not cfg["no_set"],
                         K=items[0]["segs"].shape[-2])
        model.load_state_dict(torch.load(run / "best.pth", weights_only=True, map_location="cpu"))
        scores = predict(model, items, SimpleNamespace(no_p=cfg["no_p"]), "cpu")
        if split == "val":   # stage-1 replay must equal the saved validation scores of the selected epoch
            saved = json.loads((run / "val_scores.json").read_text(encoding="utf8"))
            err = max(abs(x - y) for s1, s2 in zip(scores, saved["scores"]) for x, y in zip(s1, s2))
            assert err < 1e-3, err
            manifest["stage1_val_replay_max_abs_diff"] = err
        index = {r["qid"]: r for r in lines(ARCHIVES[split] / "index.jsonl")}
        out, added, cover0, cover1, top1_hits = [], 0, 0, 0, 0
        for it, sc in zip(items, scores):
            with np.load(ARCHIVES[split] / index[it["qid"]]["file"]) as b:
                memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
            dur = it["duration"]
            top1 = top10(sc)[0]
            if a.family:   # keep only the stage-1 winner; its variants may coincide with other pool boxes
                it = dict(it, boxes=[it["boxes"][top1]], score=it["score"][[top1]], source=it["source"][[top1]],
                          segs=it["segs"][[top1]], segmask=it["segmask"][[top1]], iou=it["iou"][[top1]],
                          stage1_winner=top1)
                sc = [0.]
            have = {tuple(x) for x in it["boxes"]}
            new, parents = [], []
            for k in top10(sc)[:a.k]:
                s0, e0 = it["boxes"][k]
                for i in range(-a.r, a.r + 1):
                    for j in range(-a.r, a.r + 1):
                        box = (int(max(0, s0 + i)), int(min(dur, e0 + j)))
                        if box[0] < box[1] and box not in have:
                            have.add(box); new.append(list(box)); parents.append(k)
            if new:
                segs, masks = zip(*(segments(memory, bx, dur, 2.0, profile) for bx in new))
                it = dict(it, boxes=it["boxes"] + new,
                          score=torch.cat([it["score"], it["score"][parents]]),
                          source=torch.cat([it["source"], torch.full((len(new),), 2, dtype=it["source"].dtype)]),
                          segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                          segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                          iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in new])]),
                          parent=parents)
            added += len(new)
            good = [hit(bx, it["windows"]) for bx in it["boxes"]]
            n0 = len(it["boxes"]) - len(new)
            cover0 += any(good[:n0]); cover1 += any(good)
            top1_hits += good[top10(sc)[0]]
            out.append(it)
        path = RUN / "inputs" / f"{name}_{split}.pt"
        torch.save(out, path)
        info = dict(n=len(out), variants=added, mean_pool=sum(len(i["boxes"]) for i in out) / len(out), sha256=digest(path))
        if split != "test":   # no label-based statistics are written for development-testing
            info.update(pool_cover_before=cover0, pool_cover_after=cover1, stage1_first=top1_hits)
        manifest["splits"][split] = info
        print(split, info, flush=True)
    (RUN / "inputs" / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
