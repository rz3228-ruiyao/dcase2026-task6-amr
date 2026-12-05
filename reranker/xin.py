"""Input-side variants of pool3 for the RR3 re-ranker (CPU). Pre-registered 11/29 (shared notes).

  sem    pool3sem_{split}.pt   pool3 + 6 per-candidate scalars in "extra" (float32):
           2 s M2D-CLAP x query-text cosine curve, z-scored over the recording:
             mean inside, max inside, mean inside minus mean of the 10 s on both sides, percentile of the inside
             mean among all seconds of the recording;
           text-free novelty (1 - cosine of the mean 1 s M2D vector over the 2 s before / after an integer time,
             z-scored over the recording) at the start and at the end.
  z      pool3z_{split}.pt     KAIST memory standardised per query (each dim: minus the mean, over the std of the
                               valid frames), then the 4 segments re-read exactly like build.segments(w = 2.0).
  dirty  pool3dirty_{split}.pt train only: per query and source s, with probability q_s = 1 - cover_val / cover_train
                               (per-source pool coverage, measured here) drop every hit (IoU >= 0.7) of source s.
                               Random(62026), drawn once. Val / test are pool3 unchanged.
Usage: xin.py sem|z|dirty [--limit N] [--base POOL]   (--base: extend another pool, output {POOL}{variant})
Output: RUN/inputs/pool3{variant}[_limN]_{split}.pt and pool3{variant}_manifest.json
"""
import os
import argparse
import json
import random
import shutil

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, hit, lines

FEAT = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/assets/castella/m2d2025_f32_v1"


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def frames(box, n):
    s, e = int(box[0]), int(box[1])
    s, e = max(0, min(s, n - 1)), max(1, min(e, n))
    return slice(s, max(e, s + 1))


def novelty(u):
    n = len(u)
    out = np.zeros(n + 1, np.float32)
    for t in range(n + 1):
        a, b = u[max(0, t - 2):t], u[t:min(n, t + 2)]
        if len(a) and len(b):
            out[t] = 1 - float(unit(a.mean(0)) @ unit(b.mean(0)))
    return zs(out)


def sem_extra(it, cache):
    vid = it["vid"]
    if vid not in cache:
        two = unit(np.load(f"{FEAT}/audio_2s_1hz/{vid}.npz")["features"].astype(np.float32))
        one = unit(np.load(f"{FEAT}/audio_1hz/{vid}.npz")["features"].astype(np.float32))
        cache.clear(); cache[vid] = (two, novelty(one))
    two, nov = cache[vid]
    text = unit(np.load(f"{FEAT}/text/qid{it['qid']}.npz")["last_hidden_state"][0].astype(np.float32))
    c = zs(two @ text)
    n = len(c)
    rows = []
    for box in it["boxes"]:
        f = frames(box, n)
        inside = c[f]
        left, right = c[max(0, f.start - 10):f.start], c[f.stop:f.stop + 10]
        outside = np.concatenate([left, right])
        m = float(inside.mean())
        rows.append([m, float(inside.max()), m - (float(outside.mean()) if len(outside) else 0.), float((c < m).mean()),
                     float(nov[min(int(box[0]), len(nov) - 1)]), float(nov[min(int(box[1]), len(nov) - 1)])])
    return torch.tensor(rows, dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("variant", choices=("sem", "z", "dirty")); ap.add_argument("--limit", type=int)
    ap.add_argument("--base", default="pool3", help="input pool to extend (default pool3; e.g. pool3xRW)")
    a = ap.parse_args()
    tag = f"_lim{a.limit}" if a.limit else ""
    name = f"{a.base}{a.variant}" if a.base != "pool3" else f"pool3{a.variant}"
    man = dict(code_sha256=digest(__file__), variant=a.variant, splits={})
    base = {sp: torch.load(RUN / "inputs" / f"{a.base}_{sp}.pt", weights_only=False)[:a.limit or None] for sp in ("train", "val", "test")}
    if a.variant == "dirty":
        cov = {sp: {s: sum(any(hit(b, it["windows"]) for b, src in zip(it["boxes"], it["source"].tolist()) if src == s)
                           for it in base[sp]) / len(base[sp]) for s in range(4)} for sp in ("train", "val")}
        q = {s: max(0., 1 - cov["val"][s] / cov["train"][s]) for s in range(4)}
        man.update(cover=cov, drop_prob=q)
        print("drop_prob", json.dumps(q), flush=True)
        rng = random.Random(62026)
    for sp, items in base.items():
        out = []
        if a.variant == "dirty" and sp != "train":
            out = items
        else:
            index = {r["qid"]: r for r in lines(ARCHIVES[sp] / "index.jsonl")} if a.variant == "z" else None
            cache = {}
            dropped = 0
            for it in items:
                if a.variant == "sem":
                    out.append(dict(it, extra=sem_extra(it, cache)))
                elif a.variant == "z":
                    with np.load(ARCHIVES[sp] / index[it["qid"]]["file"]) as zf:
                        mem = zf["memory"][zf["valid"].astype(bool)].astype(np.float32)
                    mem = (mem - mem.mean(0)) / (mem.std(0) + 1e-6)
                    segs, masks = zip(*(segments(mem, bx, it["duration"], 2.0) for bx in it["boxes"]))
                    assert torch.equal(torch.tensor(masks), it["segmask"])
                    out.append(dict(it, segs=torch.from_numpy(np.stack(segs)).half()))
                else:
                    src = it["source"].tolist()
                    good = [hit(b, it["windows"]) for b in it["boxes"]]
                    gone = {s for s in range(4) if rng.random() < q[s]}
                    keep = [i for i in range(len(src)) if not (good[i] and src[i] in gone)]
                    dropped += len(src) - len(keep)
                    assert keep, it["qid"]
                    k = torch.tensor(keep)
                    out.append(dict(it, boxes=[it["boxes"][i] for i in keep], score=it["score"][k], source=it["source"][k],
                                    segs=it["segs"][k], segmask=it["segmask"][k], iou=it["iou"][k]))
            if a.variant == "dirty":
                man["dropped_train_candidates"] = dropped
        path = RUN / "inputs" / f"{name}{tag}_{sp}.pt"
        torch.save(out, path)
        info = dict(n=len(out), mean_pool=sum(len(x["boxes"]) for x in out) / len(out), sha256=digest(path))
        if sp != "test":
            info["pool_cover"] = sum(any(hit(b, x["windows"]) for b in x["boxes"]) for x in out)
        man["splits"][sp] = info
        print(sp, json.dumps(info), flush=True)
    (RUN / "inputs" / f"{name}{tag}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
