"""Superset pool for the second batch of the final-system checks (CPU). Pre-registered 12/10 (shared notes,
"最终系统补充实验（两批）", items 4 and 6).

  build   poolY_{train,val,test}.pt = pool3M with only sources 0 (KAIST orange) and 1 (KAIST green), plus 10 native candidates
          each of 8 RM2023s42, 9 RM2023s17, 10 HM2023s42, 11 HM2023s17 (detector-seed replicates) and 12 Rxf (train: the
          RM2023f{k} fold model that never saw the recording, k = its fold; val / test: the full RM2023, as in the final
          system). Candidates are built like swap.build / win_pool.append (integer-second boxes in rank order, 4 segments
          from the KAIST memory with build.segments(w = 2.0), IoU = max over the reference windows).
          The queue then runs xin.py sem, gmemb.py (K2023f; RM2023f stride 2) and mmerge.py -> poolYsemkrmxm.
  check   poolYsemkrmxm kept to {0, 1} equals pool3Msemkrmxm kept to {0, 1} (train, val_v0-3), and the Rxf arm's val_v0-3
          equal pool3Msemkrmxm_d3's (same candidates, segments, scalars).
  arm T   poolYsemkrmxm_<T>_{train,val_v0-3,val}: keep {0, 1, id(T)} and relabel id(T) to 2 (R replicates, Rxf) or 5 (H
          replicates), so the source ids equal RRM_noW's / WIN_H's.
Usage: seed_pool.py build | seed_pool.py check | seed_pool.py arm T
"""
import json
import os
import sys

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, iou, lines
from win_pool import equal_items
from xmem import link

INP = RUN / "inputs"
CACHE = RUN / "xfit" / "cache"
XF = RUN / "xfit"
NEW = {"Rs42": (8, "RM2023s42", 2), "Rs17": (9, "RM2023s17", 2), "Hs42": (10, "HM2023s42", 5), "Hs17": (11, "HM2023s17", 5),
       "Rxf": (12, None, 2)}
BASE = "poolYsemkrmxm"
VAL = [f"val_v{k}" for k in range(4)]


def natives(split):
    nat = {t: {x["qid"]: x for x in lines(CACHE / f"{d}_{split}_native.jsonl")} for t, (_, d, _) in NEW.items() if d}
    if split == "train":
        folds = json.loads((XF / "folds.json").read_text(encoding="utf8"))["fold_of_vid"]
        fold = [{x["qid"]: x for x in lines(CACHE / f"RM2023f{k}_train_native.jsonl")} for k in range(4)]
        seen = [{q.rsplit("_", 1)[0] for q in (XF / "folds" / f"train_f{k}.txt").read_text(encoding="utf8").split()}
                for k in range(4)]
        nat["Rxf"] = {}
        for q in fold[0]:
            k = int(folds[fold[0][q]["vid"]])
            assert fold[0][q]["vid"] not in seen[k], q
            nat["Rxf"][q] = fold[k][q]
    else:
        nat["Rxf"] = {x["qid"]: x for x in lines(CACHE / f"RM2023_{split}_native.jsonl")}
    return nat


def append(it, nat, memory):
    boxes, scores, sources = [], [], []
    for t, (sid, _, _) in NEW.items():
        x = nat[t][it["qid"]]
        assert x["vid"] == it["vid"] and len(x["pred_relevant_windows"]) == 10, (t, it["qid"])
        for s, e, p in x["pred_relevant_windows"]:
            boxes.append([int(s), int(e)]); scores.append(float(p)); sources.append(sid)
    segs, masks = zip(*(segments(memory, bx, it["duration"], 2.0) for bx in boxes))
    return dict(it, boxes=it["boxes"] + boxes,
                score=torch.cat([it["score"], torch.tensor(scores, dtype=it["score"].dtype)]),
                source=torch.cat([it["source"], torch.tensor(sources, dtype=it["source"].dtype)]),
                segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in boxes],
                                                       dtype=it["iou"].dtype)]))


def keep(it, ids):
    """win_pool.keep, also for items without the "extra" scalars (pool3M, before xin.py sem)."""
    k = [i for i in range(len(it["boxes"])) if int(it["source"][i]) in ids]
    assert k, it["qid"]
    out = dict(it, boxes=[it["boxes"][i] for i in k])
    for key in ("score", "source", "segs", "segmask", "iou", "extra"):
        if key in it:
            out[key] = it[key][k]
    return out


def save(items, name, man):
    path = INP / f"{name}.pt"
    part = path.with_name(path.name + ".part")
    torch.save(items, part)
    assert len(torch.load(part, weights_only=False)) == len(items), part
    os.replace(part, path)
    man["files"][name] = dict(n=len(items), sha256=digest(path))
    print(name, len(items), flush=True)


def build():
    man = dict(code_sha256=digest(__file__), new={t: v[:2] for t, v in NEW.items()}, files={})
    for split in ("train", "val", "test"):
        base = torch.load(INP / f"pool3M_{split}.pt", weights_only=False)
        nat = natives(split)
        index = {r["qid"]: r for r in lines(ARCHIVES[split] / "index.jsonl")}
        out = []
        for it in base:
            with np.load(ARCHIVES[split] / index[it["qid"]]["file"]) as b:
                memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
            out.append(append(keep(it, {0, 1}), nat, memory))
        save(out, f"poolY_{split}", man)
    (INP / "poolY_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def relabel(it, ids, to):
    it = keep(it, ids)
    src = it["source"].clone()
    for a, b in to.items():
        src[src == a] = b
    return dict(it, source=src)


def arm(tag):
    sid, _, to = NEW[tag]
    out = f"{BASE}_{tag}"
    man = dict(code_sha256=digest(__file__), base=BASE, keep=[0, 1, sid], relabel={sid: to}, files={})
    for f in ["train"] + VAL:
        items = [relabel(it, {0, 1, sid}, {sid: to}) for it in torch.load(INP / f"{BASE}_{f}.pt", weights_only=False)]
        save(items, f"{out}_{f}", man)
    link(f"{out}_val_v0", f"{out}_val", man)
    (INP / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def check():
    for f in ["train"] + VAL:
        a = [keep(it, {0, 1}) for it in torch.load(INP / f"{BASE}_{f}.pt", weights_only=False)]
        b = [keep(it, {0, 1}) for it in torch.load(INP / f"pool3Msemkrmxm_{f}.pt", weights_only=False)]
        assert len(a) == len(b), f
        for x, y in zip(a, b):
            equal_items(x, y)
        print("check {0,1}", f, flush=True)
    arm("Rxf")
    for f in VAL:
        a = torch.load(INP / f"{BASE}_Rxf_{f}.pt", weights_only=False)
        b = torch.load(INP / f"pool3Msemkrmxm_d3_{f}.pt", weights_only=False)
        assert len(a) == len(b), f
        for x, y in zip(a, b):
            equal_items(x, y)
        print("check Rxf", f, "== pool3Msemkrmxm_d3", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "check":
        check()
    else:
        if not (INP / f"{BASE}_{sys.argv[2]}_manifest.json").exists():
            arm(sys.argv[2])
