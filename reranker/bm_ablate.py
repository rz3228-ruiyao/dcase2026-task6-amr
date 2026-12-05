"""Ablation pools of the all-BiMamba final system RRM (CPU). Pre-registered 12/05 (shared notes, "全 BiMamba 最终系统（RRM）+ 两块
逐项消融"). Every variant changes exactly one thing of pool3Msemkrmxm (train + val_v0-3; val = link to v0). Test is not built.

Block 1 (input side, several detectors)
  d0 / d1 / d2 / d3   drop every candidate of source 0 (KAIST orange) / 1 (KAIST green) / 2 (RM2023, overlapping window) /
                      3 (WM2023, 2 s window); source ids unchanged; boxes, score, source, segs, segmask, iou, extra filtered together
  d23                 drop sources 2 and 3 (only the KAIST pool remains)
  kmem                keep segments 0-3 (K2023f fold memory) only, i.e. no RM2023f memory
Block 2 (re-ranker)
  nosem               drop the 6 per-candidate CLAP / novelty scalars ("extra")
  inside              segmask False (and segs zero) for every segment except "inside" of each family (segments 0 and 4)
  noxf                memory not cross-fitted: segments 0-3 re-read from the full-train K2023, 4-7 from the full-train RM2023
                      (stride 2), the same model for train and val (all 4 val versions identical)
Checks: noxf re-reads with build.segments(w = 2.0) via xmem.reread, which asserts segmask equals the base's; every other variant
asserts it keeps the candidates / segments it should, in order.
Usage: bm_ablate.py [VARIANT ...]   (default: all)      Output: RUN/inputs/pool3Msemkrmxm_{variant}_{train,val_v0-3,val}
"""
import json
import sys

import torch

from common import RUN, digest
from gmem import memories
from xmem import XF, link, reread, save

BASE = "pool3Msemkrmxm"
FILES = ["train"] + [f"val_v{k}" for k in range(4)]
CAND = ("score", "source", "segs", "segmask", "iou", "extra")
DROP = {"d0": {0}, "d1": {1}, "d2": {2}, "d3": {3}, "d23": {2, 3}}


def drop(it, gone):
    keep = [i for i in range(len(it["boxes"])) if int(it["source"][i]) not in gone]
    assert keep, it["qid"]
    out = dict(it, boxes=[it["boxes"][i] for i in keep])
    for k in CAND:
        out[k] = it[k][keep]
    return out


def kmem(it):
    assert it["segs"].shape[1] == 8
    return dict(it, segs=it["segs"][:, :4].clone(), segmask=it["segmask"][:, :4].clone())


def nosem(it):
    out = dict(it); del out["extra"]
    return out


def inside(it):
    assert it["segs"].shape[1] == 8
    segs, mask = it["segs"].clone(), it["segmask"].clone()
    for j in (1, 2, 3, 5, 6, 7):
        segs[:, j] = 0; mask[:, j] = False
    return dict(it, segs=segs, segmask=mask)


def noxf(items, split):
    k = memories(XF / "cache" / f"K2023_{split}.pt", 1)
    r = memories(XF / "cache" / f"RM2023_{split}.pt", 2)
    out = []
    for it in items:
        a = reread(dict(it, segs=it["segs"][:, :4], segmask=it["segmask"][:, :4]), k[it["qid"]])
        b = reread(dict(it, segs=it["segs"][:, 4:], segmask=it["segmask"][:, 4:]), r[it["qid"]])
        out.append(dict(it, segs=torch.cat([a["segs"], b["segs"]], 1), segmask=torch.cat([a["segmask"], b["segmask"]], 1)))
    return out


def variant(name):
    out = f"{BASE}_{name}"
    man = dict(code_sha256=digest(__file__), base=BASE, variant=name, files={})
    for f in FILES:
        if name == "noxf" and f not in ("train", "val_v0"):
            link(f"{out}_val_v0", f"{out}_{f}", man)
            continue
        items = torch.load(RUN / "inputs" / f"{BASE}_{f}.pt", weights_only=False)
        if name in DROP:
            new = [drop(it, DROP[name]) for it in items]
        elif name == "noxf":
            new = noxf(items, "train" if f == "train" else "val")
        else:
            new = [{"kmem": kmem, "nosem": nosem, "inside": inside}[name](it) for it in items]
        assert [x["qid"] for x in new] == [y["qid"] for y in items]
        save(new, f"{out}_{f}", man)
        del items, new
    link(f"{out}_val_v0", f"{out}_val", man)
    (RUN / "inputs" / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def main():
    names = sys.argv[1:] or [*DROP, "kmem", "nosem", "inside", "noxf"]
    for n in names:
        if (RUN / "inputs" / f"{BASE}_{n}_manifest.json").exists():
            print("skip", n, flush=True); continue
        variant(n)


if __name__ == "__main__":
    main()
