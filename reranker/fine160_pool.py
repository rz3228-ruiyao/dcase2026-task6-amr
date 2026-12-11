"""Pools for the 160 ms re-test (CPU). Pre-registered 12/10 (shared notes, "160 ms 输入同等条件重测").

  build D   poolF<D>_{train,val,test}.pt = pool3M kept to sources {0, 1, 2} (KAIST orange, KAIST green, the overlapping-window
            detector RM2023: exactly the final system's candidates) plus the 10 native candidates of detector D as source 3
            (built like seed_pool.append: integer-second boxes in rank order, 4 segments from the KAIST memory, w = 2.0).
            The queue then runs xin.py sem, gmemb.py (K2023f; RM2023f stride 2) and mmerge.py -> poolF<D>semkrmxm.
  check D   poolF<D>semkrmxm kept to {0, 1, 2} equals pool3Msemkrmxm_d3 (train, val_v0-3): the final system's input exactly.
  arm D     poolF<D>semkrmxm_add_* = all four sources (final system + D);  poolF<D>semkrmxm_rep_* = {0, 1, 3} with 3 relabelled
            to 2 (D in place of the overlapping-window detector; memories unchanged).
Usage: fine160_pool.py build D | check D | arm D      (D = a detector folder name under xfit/, cached in xfit/cache)
"""
import json
import sys

import numpy as np
import torch

from common import ARCHIVES, RUN, digest, lines
from seed_pool import CACHE, INP, VAL, append as _append, keep, relabel, save
import seed_pool
from win_pool import equal_items
from xmem import link


def build(det):
    seed_pool.NEW = {det: (3, det, 3)}          # append() iterates NEW: one detector, source id 3
    man = dict(code_sha256=digest(__file__), detector=det, source=3, files={})
    for split in ("train", "val", "test"):
        base = torch.load(INP / f"pool3M_{split}.pt", weights_only=False)
        nat = {det: {x["qid"]: x for x in lines(CACHE / f"{det}_{split}_native.jsonl")}}
        index = {r["qid"]: r for r in lines(ARCHIVES[split] / "index.jsonl")}
        out = []
        for it in base:
            with np.load(ARCHIVES[split] / index[it["qid"]]["file"]) as b:
                memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
            out.append(_append(keep(it, {0, 1, 2}), nat, memory))
        save(out, f"poolF{det}_{split}", man)
    (INP / f"poolF{det}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def check(det):
    base = f"poolF{det}semkrmxm"
    for f in ["train"] + VAL:
        a = [keep(it, {0, 1, 2}) for it in torch.load(INP / f"{base}_{f}.pt", weights_only=False)]
        b = torch.load(INP / f"pool3Msemkrmxm_d3_{f}.pt", weights_only=False)
        assert len(a) == len(b), f
        for x, y in zip(a, b):
            equal_items(x, y)
        print("check", det, f, "{0,1,2} == pool3Msemkrmxm_d3", flush=True)


def arm(det):
    base = f"poolF{det}semkrmxm"
    for tag, ids, to in (("add", {0, 1, 2, 3}, {}), ("rep", {0, 1, 3}, {3: 2})):
        out = f"{base}_{tag}"
        if (INP / f"{out}_manifest.json").exists():
            continue
        man = dict(code_sha256=digest(__file__), base=base, keep=sorted(ids), relabel=to, files={})
        for f in ["train"] + VAL:
            items = [relabel(it, ids, to) for it in torch.load(INP / f"{base}_{f}.pt", weights_only=False)]
            save(items, f"{out}_{f}", man)
        link(f"{out}_val_v0", f"{out}_val", man)
        (INP / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    {"build": build, "check": check, "arm": arm}[sys.argv[1]](sys.argv[2])
