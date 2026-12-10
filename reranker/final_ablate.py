"""Ablation inputs of the final system RRM_noW (CPU). Pre-registered 12/10 (shared notes, "最终系统补充实验（两批）").

Every variant starts from pool3Msemkrmxm, drops source 3 (the 2-second-window detector), then applies one change, exactly as
pool3Msemkrmxm_d3 = the final system's input. Output: RUN/inputs/now_<variant>_{train,val_v0-3,val} (+ manifest).
  nosem / inside / kmem / noxf / noO / noG   the bm_ablate transforms (noO = drop source 0, noG = drop source 1)
  rmem     keep segments 4-7 only (the overlapping-window fold memory), i.e. no K2023f memory
  nosrc    every candidate's source id set to 0 (the re-ranker's source embedding then sees one source)
  top3 / top5   keep only the first 3 / 5 candidates of source 2 (R's own rank order; asserted non-increasing score)
Check (first variant built): drop({3}) of pool3Msemkrmxm train and val_v0 equals pool3Msemkrmxm_d3.
Usage: final_ablate.py [VARIANT ...]   (default: all)
"""
import json
import os
import sys

import torch

from bm_ablate import drop, inside, kmem, noxf, nosem
from common import RUN, digest
from win_pool import equal_items
from xmem import link

INP = RUN / "inputs"
BASE = "pool3Msemkrmxm"
FILES = ["train"] + [f"val_v{k}" for k in range(4)]
ALL = ("nosem", "inside", "kmem", "rmem", "noxf", "noO", "noG", "nosrc", "top3", "top5")


def rmem(it):
    assert it["segs"].shape[1] == 8
    return dict(it, segs=it["segs"][:, 4:].clone(), segmask=it["segmask"][:, 4:].clone())


def nosrc(it):
    return dict(it, source=torch.zeros_like(it["source"]))


def top(k):
    def f(it):
        idx = [i for i in range(len(it["boxes"])) if int(it["source"][i]) == 2]
        sc = [float(it["score"][i]) for i in idx]
        assert len(idx) == 10 and all(a >= b for a, b in zip(sc, sc[1:])), it["qid"]
        gone = set(idx[k:])
        keep = [i for i in range(len(it["boxes"])) if i not in gone]
        out = dict(it, boxes=[it["boxes"][i] for i in keep])
        for key in ("score", "source", "segs", "segmask", "iou", "extra"):
            out[key] = it[key][keep]
        return out
    return f


ONE = {"nosem": nosem, "inside": inside, "kmem": kmem, "rmem": rmem, "nosrc": nosrc, "top3": top(3), "top5": top(5),
       "noO": lambda it: drop(it, {0}), "noG": lambda it: drop(it, {1})}


def save(items, name, man):
    path = INP / f"{name}.pt"
    part = path.with_name(path.name + ".part")
    torch.save(items, part)
    assert len(torch.load(part, weights_only=False)) == len(items), part
    os.replace(part, path)
    man["files"][name] = dict(n=len(items), sha256=digest(path))
    print(name, len(items), flush=True)


def self_check():
    for f in ("train", "val_v0"):
        a = [drop(it, {3}) for it in torch.load(INP / f"{BASE}_{f}.pt", weights_only=False)]
        b = torch.load(INP / f"{BASE}_d3_{f}.pt", weights_only=False)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_items(x, y)
        print("check drop{3}", f, "== pool3Msemkrmxm_d3", flush=True)


def variant(name):
    out = f"now_{name}"
    man = dict(code_sha256=digest(__file__), base=BASE, variant=name, then="drop source 3", files={})
    for f in FILES:
        if name == "noxf" and f != "train" and f != "val_v0":
            link(f"{out}_val_v0", f"{out}_{f}", man)
            continue
        items = [drop(it, {3}) for it in torch.load(INP / f"{BASE}_{f}.pt", weights_only=False)]   # drop first (filters commute)
        new = noxf(items, "train" if f == "train" else "val") if name == "noxf" else [ONE[name](it) for it in items]
        assert [x["qid"] for x in new] == [y["qid"] for y in items]
        save(new, f"{out}_{f}", man)
        del items, new
    link(f"{out}_val_v0", f"{out}_val", man)
    (INP / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def main():
    names = sys.argv[1:] or ALL
    checked = (RUN / "analysis" / "final_ablate_check.done").exists()
    for n in names:
        if (INP / f"now_{n}_manifest.json").exists():
            print("skip", n, flush=True); continue
        if not checked:
            self_check()
            (RUN / "analysis" / "final_ablate_check.done").write_text("drop{3}(pool3Msemkrmxm) == pool3Msemkrmxm_d3 (train, val_v0)\n",
                                                                      encoding="utf8")
            checked = True
        variant(n)


if __name__ == "__main__":
    main()
