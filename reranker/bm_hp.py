"""Hyper-parameter pools of the all-BiMamba final system RRM (CPU). Pre-registered 12/05 (shared notes, "RRM 超参数消融"; user: "补").
The proposal's re-ranker hyper-parameters, redone on RRM. Each variant changes only the audio segments of pool3Msemkrmxm
(train + val_v0-3; val = link to v0); boxes, scores, sources, text, the 6 extra scalars and IoU are untouched.
  w1 / w4   edge half-width 1 s / 4 s instead of 2 s (build.segments w), both memory families (8 segments)
  m2d       the raw 1 Hz M2D-CLAP audio features (build.M2D_AUDIO, the KAIST input, 768-d) instead of both memories: 4 segments, w = 2
  both      each family's memory and M2D side by side on the same 1 Hz frames (256 + 768 = 1,024-d, as build.py "both"), 8 segments
Memory sources exactly as gmemb.py: a training query in fold j <- fold model j (K2023f stride 1, RM2023f stride 2); val version k <-
fold model k. Check (--check): w = 2 with the memories reproduces pool3Msemkrmxm segs / segmask exactly on train and val_v0.
Usage: bm_hp.py [--check] [VARIANT ...]     Output: RUN/inputs/pool3Msemkrmxm_{variant}_*
"""
import json
import sys

import numpy as np
import torch

from build import segments
from common import M2D_AUDIO, RUN, digest
from gmem import memories, part_of
from xmem import XF, link, save

BASE = "pool3Msemkrmxm"
W = {"w1": 1.0, "w4": 4.0}


def m2d_seq(vid, cache={}):
    if vid not in cache:
        cache[vid] = np.load(M2D_AUDIO / f"{vid}.npz")["features"].astype(np.float32)
    return cache[vid]


def side(a, b):
    n = min(len(a), len(b))
    assert abs(len(a) - len(b)) <= 1, (len(a), len(b))
    return np.concatenate([a[:n], b[:n]], 1)


def segs_for(it, seqs, w):
    out, masks = [], []
    for seq in seqs:
        s, m = zip(*(segments(seq, b, it["duration"], w) for b in it["boxes"]))
        out.append(np.stack(s)); masks.append(torch.tensor(m))
    return torch.from_numpy(np.concatenate(out, 1)).half(), torch.cat(masks, 1)


def make(it, k, r, variant):
    if variant == "check":
        segs, mask = segs_for(it, [k, r], 2.0)
    elif variant in W:
        segs, mask = segs_for(it, [k, r], W[variant])
    elif variant == "m2d":
        segs, mask = segs_for(it, [m2d_seq(it["vid"])], 2.0)
    else:
        m = m2d_seq(it["vid"])
        segs, mask = segs_for(it, [side(k, m), side(r, m)], 2.0)
    return dict(it, segs=segs, segmask=mask)


def files():
    """Yields (file name, items, {qid: (K memory, RM memory)}) for train (out-of-fold) and val_v0-3."""
    part, n = part_of("f4")
    tr = torch.load(RUN / "inputs" / f"{BASE}_train.pt", weights_only=False)
    mem = {}
    for j in range(n):
        want = {it["qid"] for it in tr if part[it["vid"]] == j}
        km = memories(XF / "cache" / f"K2023f{j}_train.pt", 1, want)
        rm = memories(XF / "cache" / f"RM2023f{j}_train.pt", 2, want)
        mem |= {q: (km[q], rm[q]) for q in want}
    yield "train", tr, mem
    del tr, mem
    for k in range(4):
        va = torch.load(RUN / "inputs" / f"{BASE}_val_v{k}.pt", weights_only=False)
        km, rm = memories(XF / "cache" / f"K2023f{k}_val.pt", 1), memories(XF / "cache" / f"RM2023f{k}_val.pt", 2)
        yield f"val_v{k}", va, {q: (km[q], rm[q]) for q in km}


def check():
    for f, items, mem in files():
        if f not in ("train", "val_v0"):
            continue
        for it in items:
            x = make(it, *mem[it["qid"]], "check")
            assert torch.equal(x["segs"], it["segs"]) and torch.equal(x["segmask"], it["segmask"]), (f, it["qid"])
        print("check ok", f, len(items), flush=True)


def main():
    if "--check" in sys.argv:
        check(); return
    todo = [v for v in (sys.argv[1:] or ["w1", "w4", "m2d", "both"])
            if not (RUN / "inputs" / f"{BASE}_{v}_manifest.json").exists()]
    mans = {v: dict(code_sha256=digest(__file__), base=BASE, variant=v, files={}) for v in todo}
    for f, items, mem in files():
        for v in todo:
            if v == "m2d" and f.startswith("val_v") and f != "val_v0":
                continue                                   # M2D does not depend on the fold model
            save([make(it, *mem[it["qid"]], v) for it in items], f"{BASE}_{v}_{f}", mans[v])
    for v in todo:
        if v == "m2d":
            for k in (1, 2, 3):
                link(f"{BASE}_m2d_val_v0", f"{BASE}_m2d_val_v{k}", mans[v])
        link(f"{BASE}_{v}_val_v0", f"{BASE}_{v}_val", mans[v])
        (RUN / "inputs" / f"{BASE}_{v}_manifest.json").write_text(json.dumps(mans[v], indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
