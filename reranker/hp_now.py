"""The proposal's re-ranker hyper-parameters on the final system RRM_noW (CPU). Pre-registered 12/10 (shared notes, "proposal
超参数在最终系统上重测"; user: "现在跑，1 点前完").
Inputs now_{w1,w4,m2d,both}_{train,val_v0-3,val} = bm_hp.py's pool3Msemkrmxm_{w1,w4,m2d,both} with source 3 (the 2-second-window
detector) dropped, as final_ablate.py builds its variants (drop and the segment change commute: segments are per candidate).
Check (each variant, train and val_v0): everything but segs / segmask equals pool3Msemkrmxm_d3 (boxes, scores, sources, the 6
scalars, IoU, text).
Usage: hp_now.py [VARIANT ...]
"""
import json
import sys

import torch

from bm_ablate import drop
from common import RUN, digest
from final_ablate import FILES, save
from xmem import link

INP = RUN / "inputs"
ALL = ("w1", "w4", "m2d", "both")
SAME = ("qid", "vid", "boxes", "score", "source", "iou", "extra", "windows", "duration")


def check(a, b, f):
    assert len(a) == len(b), f
    for x, y in zip(a, b):
        for k in SAME:
            if k in y:
                vx, vy = x[k], y[k]
                assert (torch.equal(vx, vy) if torch.is_tensor(vy) else vx == vy), (f, x["qid"], k)
        assert len(x["segs"]) == len(y["segs"]), (f, x["qid"])          # m2d has 4 segments, the others 8


def variant(v):
    out = f"now_{v}"
    man = dict(code_sha256=digest(__file__), base=f"pool3Msemkrmxm_{v}", then="drop source 3", files={})
    for f in FILES:
        items = [drop(it, {3}) for it in torch.load(INP / f"pool3Msemkrmxm_{v}_{f}.pt", weights_only=False)]
        if f in ("train", "val_v0"):
            check(items, torch.load(INP / f"pool3Msemkrmxm_d3_{f}.pt", weights_only=False), f)
            print("check", v, f, "== pool3Msemkrmxm_d3 apart from segments", flush=True)
        save(items, f"{out}_{f}", man)
        del items
    link(f"{out}_val_v0", f"{out}_val", man)
    (INP / f"{out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    for v in sys.argv[1:] or ALL:
        if not (INP / f"now_{v}_manifest.json").exists():
            variant(v)
