"""Superset pool and subset arms for the detector-window study (CPU). Pre-registered 12/10 (shared notes, "检测器窗口的逐步加入实验").

  build   poolX_{train,val,test}.pt = pool3M (sources 0 KAIST orange, 1 KAIST green, 2 R = RM2023, 3 W = WM2023) + the native
          10 candidates of 4 K2023, 5 H = HM2023, 6 V = VM2023, 7 F = FM2023 (rerank_v2/xfit/cache), each built exactly like
          swap.build: integer-second boxes in rank order, 4 segments read from the KAIST memory with build.segments(w = 2.0),
          IoU = max over the reference windows. Checks: candidates 0..33 of every item equal pool3M's (all keys).
  arm S   poolXsemkrmxm_<S>_{train,val_v0..3,val}: keep sources {0, 1} + the detectors in S (letters of KRWHVF), ids unchanged
          (same filter as bm_ablate.drop). Test is built only with --test.
  check   poolXsemkrmxm filtered to {0,1,2,3} must equal pool3Msemkrmxm in every file (train, val_v0..3), all keys.
Usage: win_pool.py build | win_pool.py check | win_pool.py arm S [--test]
"""
import json
import os
import sys

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, hit, iou, lines
from xmem import link

INP = RUN / "inputs"
CACHE = RUN / "xfit" / "cache"
SRC = {"R": 2, "W": 3, "K": 4, "H": 5, "V": 6, "F": 7}
NEWDET = {"K": "K2023", "H": "HM2023", "V": "VM2023", "F": "FM2023"}
TENS = ("score", "source", "segs", "segmask", "iou")
BASE = "poolXsemkrmxm"
VAL = [f"val_v{k}" for k in range(4)]


def append(it, nat, memory):
    boxes, scores, sources = [], [], []
    for r in ("K", "H", "V", "F"):
        x = nat[r][it["qid"]]
        assert x["vid"] == it["vid"] and len(x["pred_relevant_windows"]) == 10, (r, it["qid"])
        for s, e, p in x["pred_relevant_windows"]:
            boxes.append([int(s), int(e)]); scores.append(float(p)); sources.append(SRC[r])
    segs, masks = zip(*(segments(memory, bx, it["duration"], 2.0) for bx in boxes))
    return dict(it, boxes=it["boxes"] + boxes,
                score=torch.cat([it["score"], torch.tensor(scores, dtype=it["score"].dtype)]),
                source=torch.cat([it["source"], torch.tensor(sources, dtype=it["source"].dtype)]),
                segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in boxes],
                                                       dtype=it["iou"].dtype)]))


def equal_items(a, b, n=None):
    """a's first n candidates (all if n is None) equal b's, and every non-candidate key is equal."""
    assert a["qid"] == b["qid"] and set(a) == set(b), a["qid"]
    n = len(b["boxes"]) if n is None else n
    assert a["boxes"][:n] == b["boxes"][:n], a["qid"]
    for k in a:
        if k == "boxes":
            continue
        if torch.is_tensor(a[k]):
            if a[k].dim() and len(a[k]) == len(a["boxes"]) and len(b[k]) == len(b["boxes"]):
                assert torch.equal(a[k][:n], b[k][:n]), (a["qid"], k)
            else:
                assert torch.equal(a[k], b[k]), (a["qid"], k)
        else:
            assert a[k] == b[k], (a["qid"], k)


def build():
    man = dict(code_sha256=digest(__file__), src=SRC, det=NEWDET, splits={})
    for split in ("train", "val", "test"):
        base = torch.load(INP / f"pool3M_{split}.pt", weights_only=False)
        nat = {r: {x["qid"]: x for x in lines(CACHE / f"{d}_{split}_native.jsonl")} for r, d in NEWDET.items()}
        index = {r["qid"]: r for r in lines(ARCHIVES[split] / "index.jsonl")}
        out = []
        for it in base:
            with np.load(ARCHIVES[split] / index[it["qid"]]["file"]) as b:
                memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
            new = append(it, nat, memory)
            equal_items(new, it, len(it["boxes"]))
            out.append(new)
        path = INP / f"poolX_{split}.pt"
        torch.save(out, path)
        info = dict(n=len(out), mean_pool=round(sum(len(x["boxes"]) for x in out) / len(out), 2), sha256=digest(path))
        if split != "test":
            for r, s in SRC.items():
                sel = lambda x: [i for i in range(len(x["boxes"])) if int(x["source"][i]) == s]
                info[f"{r}_top1"] = sum(hit(x["boxes"][sel(x)[0]], x["windows"]) for x in out)
                info[f"{r}_cover"] = sum(any(hit(x["boxes"][i], x["windows"]) for i in sel(x)) for x in out)
        man["splits"][split] = info
        print(split, json.dumps(info), flush=True)
    (INP / "poolX_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def keep(it, ids):
    k = [i for i in range(len(it["boxes"])) if int(it["source"][i]) in ids]
    assert k, it["qid"]
    out = dict(it, boxes=[it["boxes"][i] for i in k])
    for key in TENS + ("extra",):
        out[key] = it[key][k]
    return out


def ids_of(letters):
    assert set(letters) <= set(SRC), letters
    return {0, 1} | {SRC[c] for c in letters}


def name_of(letters):
    return "".join(c for c in "KRWHVF" if c in letters) or "none"


def arm(letters, test=False):
    ids, tag = ids_of(letters), name_of(letters)
    out = f"{BASE}_{tag}"
    files = ["train"] + VAL + ([f"test_v{k}" for k in range(4)] if test else [])
    man = dict(code_sha256=digest(__file__), base=BASE, keep_sources=sorted(ids), files={})
    for f in files:
        path = INP / f"{out}_{f}.pt"
        if path.exists():  # only ever a finished file: written to .part first, then renamed
            man["files"][f] = dict(n=len(torch.load(path, weights_only=False)), sha256=digest(path))
            continue
        items = [keep(it, ids) for it in torch.load(INP / f"{BASE}_{f}.pt", weights_only=False)]
        part = path.with_name(path.name + ".part")
        torch.save(items, part)
        assert len(torch.load(part, weights_only=False)) == len(items), part
        os.replace(part, path)
        man["files"][f] = dict(n=len(items), sha256=digest(path))
        print(out, f, len(items), flush=True)
    link(f"{out}_val_v0", f"{out}_val", man)
    if test:
        link(f"{out}_test_v0", f"{out}_test", man)
    (INP / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")
    return out


def check():
    for f in ["train"] + VAL:
        a = [keep(it, {0, 1, 2, 3}) for it in torch.load(INP / f"{BASE}_{f}.pt", weights_only=False)]
        b = torch.load(INP / f"pool3Msemkrmxm_{f}.pt", weights_only=False)
        assert len(a) == len(b), f
        for x, y in zip(a, b):
            equal_items(x, y)
        print("check", f, "equal to pool3Msemkrmxm", len(a), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "check":
        check()
    else:
        arm(sys.argv[2], "--test" in sys.argv)
