"""改动 2 先导：边界附近的文本相关度曲线，160 ms 细特征对 1 Hz 特征（CPU only）.

Works on the "locate first, then pick edges" pools (memory_w2.0_fam{SEED}_{train,val}.pt) restricted to the
queries whose recordings have the 160 ms fine columns from the quick screen (train 442 rec / 1,100 queries,
val 170 rec / 338 queries). For each candidate and each of its two edges, the relevance curve
cos(text CLAP embedding, audio CLAP vector) is sampled at 26 points from edge-2 s to edge+2 s (0.16 s apart):
  fine : 160 ms columns (fine_win_mean: single-window, frequency-mean token, CLAP space), centre = k + offset
  c1   : 1 s window vectors (assets/castella/m2d2025_f32_v1/audio_1hz, same extractor family), centre = k + 0.5
Both curves are z-scored with the mean / std of the same query's relevance over the whole recording, and use the
identical sample points, so the only difference between the arms is time resolution. Points outside the
recording take the nearest valid value.
Outputs three inputs with the same queries and candidates:
  {base}_sub_{split}.pt    no extra scalars (control)
  {base}_c1_{split}.pt     + 52 scalars from the 1 Hz curve
  {base}_fine_{split}.pt   + 52 scalars from the 160 ms curve
Usage: fine_curves.py SEED
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
import torch

from common import RUN, digest

ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
FINE = ROOT / "runs/quick_screen/features/fine_win_mean"
ONE = ROOT / "assets/castella/m2d2025_f32_v1/audio_1hz"
TEXT = ROOT / "assets/castella/m2d2025_f32_v1/text"
OFFS = np.round(np.arange(-2, 2.0001, 0.16), 2)     # 26 points


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def curve_fn(times, rel):
    order = np.argsort(times, kind="stable")
    t, r = times[order], rel[order]
    return lambda pts: np.interp(pts, t, r)


def main(seed):
    base = f"memory_w2.0_fam{seed}"
    cache = {}
    manifest = dict(base=base, offsets=OFFS.tolist(), fine_dir=str(FINE), one_dir=str(ONE), splits={})
    for split in ("train", "val"):
        items = torch.load(RUN / "inputs" / f"{base}_{split}.pt", weights_only=False)
        sub, c1, fine = [], [], []
        for it in items:
            vid, qid = it["vid"], it["qid"]
            fpath = FINE / f"{vid}.npz"
            if not fpath.exists():
                continue
            if vid not in cache:
                z = np.load(fpath)
                m = z["mask"].astype(bool)
                k = np.repeat(np.arange(len(m))[:, None], m.shape[1], 1)
                ftimes = (k + z["offsets"])[m]
                fvec = unit(z["tokens"][m].astype(np.float32))
                one = unit(np.load(ONE / f"{vid}.npz")["features"].astype(np.float32))
                cache = {vid: (ftimes, fvec, np.arange(len(one)) + .5, one)}
            ftimes, fvec, otimes, one = cache[vid]
            text = unit(np.load(TEXT / f"qid{qid}.npz")["last_hidden_state"][0].astype(np.float32))
            frel, orel = fvec @ text, one @ text
            frel = (frel - frel.mean()) / (frel.std() + 1e-8)
            orel = (orel - orel.mean()) / (orel.std() + 1e-8)
            fc, oc = curve_fn(ftimes, frel), curve_fn(otimes, orel)
            ef, eo = [], []
            for s, e in it["boxes"]:
                pts = np.concatenate([s + OFFS, e + OFFS])
                ef.append(fc(pts)); eo.append(oc(pts))
            sub.append(it)
            c1.append(dict(it, extra=torch.tensor(np.stack(eo), dtype=torch.float32)))
            fine.append(dict(it, extra=torch.tensor(np.stack(ef), dtype=torch.float32)))
        info = {}
        for tag, data in (("sub", sub), ("c1", c1), ("fine", fine)):
            path = RUN / "inputs" / f"{base}_{tag}_{split}.pt"
            torch.save(data, path)
            info[tag] = dict(n=len(data), sha256=digest(path))
        info["recordings"] = len({it["vid"] for it in sub})
        manifest["splits"][split] = info
        print(split, info, flush=True)
    (RUN / "inputs" / f"{base}_finecurves_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")


if __name__ == "__main__":
    main(int(sys.argv[1]))
