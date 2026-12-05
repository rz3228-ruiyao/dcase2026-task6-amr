"""Generic cross-fitted memory pool from a family of fold detectors (CPU). Pre-registered 11/30 (shared notes, "10 小时计划").
Same construction as kmem.py's out-of-fold arm (base pool3sem, build.segments w = 2.0, segmask must equal pool3sem's), with:
  --fam PREFIX     cache names PREFIX{k} in xfit/cache (e.g. R2023f, K2023h, K2023o)
  --parts f4|h2|o8 recording partition: f4 = xfit 4 folds; h2 = halves, o8 = eighths (folds28.json, nested with f4)
  --stride S       keep every S-th memory frame (R2023f runs at 2 Hz, centres 0.5, 1.0, ...; S = 2 keeps k + 0.5 -> 1 Hz)
Training query in part j <- PREFIX{j} (trained without part j); val / test version k <- PREFIX{k}.
Outputs (RUN/inputs): OUT_train, OUT_{val,test}_v{k}, OUT_{val,test} (links to _v0), OUT_manifest.json
Usage: gmem.py --fam R2023f --parts f4 --out pool3semrxm --stride 2
"""
import argparse
import json

from pathlib import Path

import numpy as np
import torch

from common import RUN, digest
from xmem import XF, SPLITS, link, reread, save

TRAIN_LIST = {"f4": "train_f{}.txt", "h2": "train_h{}.txt", "o8": "train_o{}.txt"}


def part_of(parts):
    fold = json.loads((XF / "folds.json").read_text(encoding="utf8"))["fold_of_vid"]
    if parts == "f4":
        return {v: int(f) for v, f in fold.items()}, 4
    if parts == "h2":
        return {v: int(h) for v, h in json.loads((XF / "folds28.json").read_text(encoding="utf8"))["half_of_vid"].items()}, 2
    return {v: int(o) for v, o in json.loads((XF / "folds28.json").read_text(encoding="utf8"))["octant_of_vid"].items()}, 8


def memories(path, stride, want=None):
    slim = Path(path).parent.parent / "mem" / (Path(path).stem + ".npz")
    if not Path(path).exists() and slim.exists():   # data release: per-query memory already at 1 Hz (slim_mem.py)
        with np.load(slim) as z:
            return {q: z[q] for q in z.files if want is None or q in want}
    out = {}
    for it in torch.load(path, weights_only=False):
        if want is not None and it["qid"] not in want:
            continue
        c, m = it["centers"].numpy(), it["memory"].numpy()
        c, m = c[::stride], m[::stride]
        assert np.allclose(c, np.arange(len(c)) + 0.5), (path, it["qid"])
        out[it["qid"]] = m.astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", required=True); ap.add_argument("--parts", required=True, choices=TRAIN_LIST)
    ap.add_argument("--out", required=True); ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    part, n = part_of(a.parts)
    man = dict(code_sha256=digest(__file__), fam=a.fam, parts=a.parts, stride=a.stride, files={})
    trained = {k: set((XF / "folds" / TRAIN_LIST[a.parts].format(k)).read_text(encoding="utf8").split()) for k in range(n)}
    base = {sp: torch.load(RUN / "inputs" / f"pool3sem_{sp}.pt", weights_only=False) for sp in SPLITS}
    tr = base["train"]; pq = {it["qid"]: part[it["vid"]] for it in tr}
    oof = {}
    for k in range(n):
        need = {q for q, p in pq.items() if p == k}
        assert need and not (need & trained[k]), k
        mem = memories(XF / "cache" / f"{a.fam}{k}_train.pt", a.stride, need)
        for it in tr:
            if it["qid"] in need:
                oof[it["qid"]] = reread(it, mem[it["qid"]])
        del mem
    save([oof[it["qid"]] for it in tr], f"{a.out}_train", man)
    for sp in ("val", "test"):
        for k in range(n):
            mem = memories(XF / "cache" / f"{a.fam}{k}_{sp}.pt", a.stride)
            save([reread(it, mem[it["qid"]]) for it in base[sp]], f"{a.out}_{sp}_v{k}", man)
        link(f"{a.out}_{sp}_v0", f"{a.out}_{sp}", man)
    (RUN / "inputs" / f"{a.out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
