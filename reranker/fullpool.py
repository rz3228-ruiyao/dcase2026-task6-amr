"""Test inputs over 1,333 queries (the frozen 1,185 + 148 with features outside the cohort) for every system scored on test (CPU).
User 11/30: "直接补齐输入以后打分". Pre-registered in the shared notes ("测试集补齐到 1,333 条并第五次打分").
Exactly the constructions of pool3.py, xin.py sem, gmem.py (K2023f stride 1 / R2023f stride 2) and mmerge.py, with:
  R / W candidates   full_version/full_test/cache/{R2023,W2023}_test_native.jsonl   (fulltest_v.py; 1,185 part identical to cache/)
  fold memories      rerank_v2/xfit/full_test_cache/{K,R}2023f{k}_test.pt          (xfit_fulltest.py; 1,185 part reproduced)
  6 sem scalars      audio from the overlay tree m2d2025_f32_v1_full1347 (559 recordings, test-time grids for the 61 long ones),
                     text from m2d2025_f32_v1/text (text features do not depend on audio)
Outputs (RUN/inputs; test only, train / val hard-linked to the existing files so train.py / train_xm.py read them unchanged):
  pool3F, pool3semF, pool3semkxmF (_test_v0-3), pool3semkrxmF (_test_v0-3)
Check: restricted to the 1,185 cohort, every new test file equals the existing one exactly (boxes, score, source, segs, segmask,
iou, extra); queries are in official order.
Usage: fullpool.py
"""
import json
import os

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, iou, lines
from gmem import memories
from xin import frames, novelty, unit, zs
from xmem import reread

INP = RUN / "inputs"
FT = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/full_version/full_test/cache"
XFT = RUN / "xfit" / "full_test_cache"
OVER = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/assets/castella/m2d2025_f32_v1_full1347"
TEXT = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/assets/castella/m2d2025_f32_v1/text"
KEYS = ("score", "source", "segs", "segmask", "iou", "extra")


def same(new, old_name):
    old = torch.load(INP / f"{old_name}.pt", weights_only=False)
    idx = {it["qid"]: it for it in new}
    for y in old:
        x = idx[y["qid"]]
        assert x["boxes"] == y["boxes"] and set(x) == set(y), (old_name, y["qid"])
        for k in KEYS:
            if k in y:
                assert torch.equal(x[k], y[k]), (old_name, y["qid"], k)
    return len(old)


def save(items, name, man, ref=None):
    path = INP / f"{name}.pt"
    torch.save(items, path)
    man["files"][name] = dict(n=len(items), sha256=digest(path), **({"identical_on_cohort": same(items, ref)} if ref else {}))
    print(name, man["files"][name], flush=True)


def link(src, dst, man):
    s, d = INP / f"{src}.pt", INP / f"{dst}.pt"
    if d.exists():
        d.unlink()
    os.link(s, d)
    man["links"][dst] = src


def pool3_test():
    base = torch.load(INP / "memory_w2.0_test.pt", weights_only=False)
    det = {n: {r["qid"]: r for r in lines(f"{FT}/{n}_test_native.jsonl")} for n in ("R2023", "W2023")}
    index = {r["qid"]: r for r in lines(ARCHIVES["test"] / "index.jsonl")}
    out = []
    for it in base:
        if not all(it["qid"] in d for d in det.values()):
            continue
        with np.load(ARCHIVES["test"] / index[it["qid"]]["file"]) as b:
            memory = b["memory"][b["valid"].astype(bool)].astype(np.float32)
        boxes, scores, sources = [], [], []
        for n, src in (("R2023", 2), ("W2023", 3)):
            r = det[n][it["qid"]]
            assert r["vid"] == it["vid"] and len(r["pred_relevant_windows"]) == 10
            for s, e, p in r["pred_relevant_windows"]:
                boxes.append([int(s), int(e)]); scores.append(float(p)); sources.append(src)
        segs, masks = zip(*(segments(memory, bx, it["duration"], 2.0) for bx in boxes))
        out.append(dict(it, boxes=it["boxes"] + boxes,
                        score=torch.cat([it["score"], torch.tensor(scores, dtype=it["score"].dtype)]),
                        source=torch.cat([it["source"], torch.tensor(sources, dtype=it["source"].dtype)]),
                        segs=torch.cat([it["segs"], torch.from_numpy(np.stack(segs)).half()]),
                        segmask=torch.cat([it["segmask"], torch.tensor(masks)]),
                        iou=torch.cat([it["iou"], torch.tensor([max(iou(bx, g) for g in it["windows"]) for bx in boxes], dtype=it["iou"].dtype)])))
    return out


def sem(items):
    cache, out = {}, []
    for it in items:
        vid = it["vid"]
        if vid not in cache:
            two = unit(np.load(f"{OVER}/audio_2s_1hz/{vid}.npz")["features"].astype(np.float32))
            one = unit(np.load(f"{OVER}/audio_1hz/{vid}.npz")["features"].astype(np.float32))
            cache.clear(); cache[vid] = (two, novelty(one))
        two, nov = cache[vid]
        text = unit(np.load(f"{TEXT}/qid{it['qid']}.npz")["last_hidden_state"][0].astype(np.float32))
        c = zs(two @ text); n = len(c); rows = []
        for box in it["boxes"]:
            f = frames(box, n); inside = c[f]
            left, right = c[max(0, f.start - 10):f.start], c[f.stop:f.stop + 10]
            outside = np.concatenate([left, right]); m = float(inside.mean())
            rows.append([m, float(inside.max()), m - (float(outside.mean()) if len(outside) else 0.), float((c < m).mean()),
                         float(nov[min(int(box[0]), len(nov) - 1)]), float(nov[min(int(box[1]), len(nov) - 1)])])
        out.append(dict(it, extra=torch.tensor(rows, dtype=torch.float32)))
    return out


def fold(items, fam, k, stride):
    mem = memories(XFT / f"{fam}{k}_test.pt", stride)
    return [reread(it, mem[it["qid"]]) for it in items]


def main():
    man = dict(code_sha256=digest(__file__), files={}, links={})
    p3 = pool3_test()
    official = [r["qid"] for r in lines(ARCHIVES["test"] / "index.jsonl")]
    assert [x["qid"] for x in p3] == [q for q in official if q in {x["qid"] for x in p3}] and len(p3) == 1333
    save(p3, "pool3F_test", man, "pool3_test")
    ps = sem(p3); del p3
    save(ps, "pool3semF_test", man, "pool3sem_test")
    for k in range(4):
        kx = fold(ps, "K2023f", k, 1)
        save(kx, f"pool3semkxmF_test_v{k}", man, f"pool3semkxm_test_v{k}")
        rx = fold(ps, "R2023f", k, 2)
        assert all(a["boxes"] == b["boxes"] and torch.equal(a["segmask"], b["segmask"]) for a, b in zip(kx, rx))
        krx = [dict(a, segs=torch.cat([a["segs"], b["segs"]], 1), segmask=torch.cat([a["segmask"], b["segmask"]], 1)) for a, b in zip(kx, rx)]
        del rx
        save(krx, f"pool3semkrxmF_test_v{k}", man, f"pool3semkrxm_test_v{k}")
        del kx, krx
    for new, old in (("pool3F", "pool3"), ("pool3semF", "pool3sem"), ("pool3semkxmF", "pool3semkxm"), ("pool3semkrxmF", "pool3semkrxm")):
        for sp in ("train", "val"):
            link(f"{old}_{sp}", f"{new}_{sp}", man)
        if new in ("pool3semkxmF", "pool3semkrxmF"):
            for k in range(4):
                link(f"{old}_val_v{k}", f"{new}_val_v{k}", man)
            link(f"{new}_test_v0", f"{new}_test", man)
    (INP / "fullpool_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
