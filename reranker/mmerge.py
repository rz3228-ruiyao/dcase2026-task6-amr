"""Merge cross-fitted memory pools segment-wise (CPU). Pre-registered 11/30 (shared notes, "10 小时计划", 想法一 / 想法三).
Each input pool has 4 segments per candidate on the same pool3sem candidates; the output stacks them (8 or 12 segments) in the
given order. Training files are merged as they are (each part out-of-fold); val / test version k merges version k of every input
(fold model k of each family). Boxes, extra and per-pool segmask are checked equal across inputs.
Usage: mmerge.py OUT IN1 IN2 [IN3]      e.g. mmerge.py pool3semkwxm pool3semkxm pool3semxm
Outputs (RUN/inputs): OUT_train, OUT_{val,test}_v{0..3}, OUT_{val,test} (links to _v0), OUT_manifest.json
"""
import json
import sys

import torch

from common import RUN, digest
from xmem import link

INP = RUN / "inputs"


def merge(names, out_name, man):
    pools = [torch.load(INP / f"{n}.pt", weights_only=False) for n in names]
    out = []
    for xs in zip(*pools):
        x0 = xs[0]
        for y in xs[1:]:
            assert y["qid"] == x0["qid"] and y["boxes"] == x0["boxes"] and torch.equal(y["extra"], x0["extra"]) \
                and torch.equal(y["segmask"], x0["segmask"]), x0["qid"]
        out.append(dict(x0, segs=torch.cat([x["segs"] for x in xs], 1), segmask=torch.cat([x["segmask"] for x in xs], 1)))
    path = INP / f"{out_name}.pt"
    torch.save(out, path)
    man["files"][out_name] = dict(inputs=names, n=len(out), K=int(out[0]["segs"].shape[1]), sha256=digest(path))
    print(out_name, len(out), out[0]["segs"].shape, flush=True)


def main():
    out, ins = sys.argv[1], sys.argv[2:]
    man = dict(code_sha256=digest(__file__), inputs=ins, files={})
    merge([f"{n}_train" for n in ins], f"{out}_train", man)
    for sp in ("val", "test"):
        for k in range(4):
            merge([f"{n}_{sp}_v{k}" for n in ins], f"{out}_{sp}_v{k}", man)
        link(f"{out}_{sp}_v0", f"{out}_{sp}", man)
    (INP / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
