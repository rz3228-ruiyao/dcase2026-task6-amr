"""Outside-segment range of the final system RRM_noW (CPU). Pre-registered 12/10 (shared notes, "外部段读多远"; user: "最好在目前系统再测下").
Starts from pool3Msemkrmxm_d3 (the final system's input) and changes only the outside segments (3 and 7) of both memory families:
  o5 / o20   outside range 5 s / 20 s on each side instead of build.OUTER = 10 s (edge half-width w = 2 unchanged)
  noout      outside segments zeroed and masked (range 0)
Memories as gmemb.py / bm_hp.py: a training query in fold j <- fold model j (K2023f stride 1, RM2023f stride 2); val version k <- fold model k.
Check (always, before writing): range 10 reproduces pool3Msemkrmxm_d3 segs / segmask exactly on train and val_v0.
Usage: outer_hp.py [VARIANT ...]   Output: RUN/inputs/now_{variant}_{train,val_v0-3,val} (+ manifest)
"""
import json
import sys

import numpy as np
import torch

import build
from bm_hp import files as rrm_files
from common import RUN, digest
from xmem import link, save

D3 = "pool3Msemkrmxm_d3"
RANGE = {"o5": 5.0, "o20": 20.0}
ALL = ("o5", "o20", "noout")


def segments(seq, box, duration, w, outer):
    """build.segments with the outside range as a parameter (build.OUTER = 10)."""
    s, e = map(float, box)
    parts = [build.grid(s, e, build.N_IN), build.grid(s - w, s + w, build.N_EDGE), build.grid(e - w, e + w, build.N_EDGE),
             build.grid(s - w - outer, s - w, build.N_OUT) + build.grid(e + w, e + w + outer, build.N_OUT)]
    vecs, mask = [], []
    for p in parts:
        v = build.sample(seq, p, duration)
        mask.append(v is not None)
        vecs.append(v if v is not None else np.zeros(seq.shape[1]))
    return np.stack(vecs), mask


def reread(it, k, r, outer):
    out, masks = [], []
    for seq in (k, r):
        s, m = zip(*(segments(seq, b, it["duration"], 2.0, outer) for b in it["boxes"]))
        out.append(np.stack(s)); masks.append(torch.tensor(m))
    return torch.from_numpy(np.concatenate(out, 1)).half(), torch.cat(masks, 1)


def make(it, k, r, variant):
    if variant == "noout":
        segs, mask = it["segs"].clone(), it["segmask"].clone()
        for j in (3, 7):
            segs[:, j] = 0; mask[:, j] = False
        return dict(it, segs=segs, segmask=mask)
    segs, mask = reread(it, k, r, RANGE[variant])
    return dict(it, segs=segs, segmask=mask)


def main():
    assert build.OUTER == 10.0
    todo = [v for v in (sys.argv[1:] or ALL) if not (RUN / "inputs" / f"now_{v}_manifest.json").exists()]
    mans = {v: dict(code_sha256=digest(__file__), base=D3, variant=v, files={}) for v in todo}
    for f, _, mem in rrm_files():                     # memories by qid, same fold models as the final input
        items = torch.load(RUN / "inputs" / f"{D3}_{f}.pt", weights_only=False)
        if f in ("train", "val_v0"):
            for it in items:
                segs, mask = reread(it, *mem[it["qid"]], 10.0)
                assert torch.equal(segs, it["segs"]) and torch.equal(mask, it["segmask"]), (f, it["qid"])
            print("check ok", f, len(items), flush=True)
        for v in todo:
            save([make(it, *mem[it["qid"]], v) for it in items], f"now_{v}_{f}", mans[v])
        del items, mem
    for v in todo:
        link(f"now_{v}_val_v0", f"now_{v}_val", mans[v])
        (RUN / "inputs" / f"now_{v}_manifest.json").write_text(json.dumps(mans[v], indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
