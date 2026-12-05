"""Build frozen re-ranker inputs from the released KAIST System 3 caches (CPU only).

Per query: candidate boxes (10 orange refined slots + author green proposals, native integer seconds),
raw score, source (0 orange, 1 green), 4-segment means (inside / left boundary / right boundary / outside)
read RoIAlign-style from 1 Hz sequences, the M2D-CLAP text tokens, and the max IoU target.

Usage: build.py FEATURE W     FEATURE in {memory, m2d, both}; W = boundary half-width in seconds (number or 'adapt');
       optional TAG 'prof' adds inside thirds (7 segments) -> {FEATURE}_w{W}_prof_{split}.pt
Output: RUN/inputs/{FEATURE}_w{W}_{split}.pt  and a manifest with checks.
"""
import json
import sys

import numpy as np
import torch

from common import (ARCHIVES, GREEN_TRAIN, M2D_AUDIO, POOLS, RUN, TEXT, digest, discrete, iou, labels, lines)

OUTER = 10.0      # seconds read on each side for the outside segment (Q1 radius study: keep 10 s)
N_IN, N_EDGE, N_OUT = 8, 4, 4


def cxw_to_xx(cw):
    return np.stack([cw[:, 0] - cw[:, 1] / 2, cw[:, 0] + cw[:, 1] / 2], 1)


def sample(seq, points, duration):
    """Linear interpolation between 1 Hz frame centres k+0.5; points outside [0, duration] are dropped."""
    pts = np.asarray([t for t in points if 0 <= t <= duration], dtype=np.float64)
    if len(pts) == 0:
        return None
    x = np.clip(pts - 0.5, 0, len(seq) - 1)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, len(seq) - 1)
    f = (x - lo)[:, None]
    return ((1 - f) * seq[lo] + f * seq[hi]).mean(0)


def grid(a, b, n):
    return [a + (i + .5) * (b - a) / n for i in range(n)] if b > a else [a]


def segments(seq, box, duration, w, profile=False):
    s, e = map(float, box)
    width = min(5., max(1., .25 * (e - s))) if w == "adapt" else float(w)
    parts = [grid(s, e, N_IN), grid(s - width, s + width, N_EDGE), grid(e - width, e + width, N_EDGE),
             grid(s - width - OUTER, s - width, N_OUT) + grid(e + width, e + width + OUTER, N_OUT)]
    if profile:
        # inside profile: first / middle / last third of the box, 4 points each (segments 5-7)
        third = (e - s) / 3
        parts += [grid(s + k * third, s + (k + 1) * third, 4) for k in range(3)]
    vecs, mask = [], []
    for p in parts:
        v = sample(seq, p, duration)
        mask.append(v is not None)
        vecs.append(v if v is not None else np.zeros(seq.shape[1]))
    return np.stack(vecs), mask


def pool_rows(split):
    """Candidate pool per qid: list of (box, score, source). Val/test from the sealed fused exports."""
    if split != "train":
        rows = {}
        for r in lines(POOLS[split]):
            dec = sorted(r["decoder"])
            assert [d[0] for d in dec] == list(range(10))
            rows[r["qid"]] = [([int(d[1]), int(d[2])], float(d[3]), 0) for d in dec] + \
                             [([int(g[0]), int(g[1])], float(g[2]), 1) for g in r["green"]]
        return rows, {r["qid"]: [d for d in sorted(r["decoder"])] for r in lines(POOLS[split])}
    green = {r["qid"]: r["green"] for r in lines(GREEN_TRAIN)}
    return green, None


def main(feature, w, tag=""):
    w = w if w == "adapt" else float(w)
    profile = tag == "prof"
    name = f"{feature}_w{w}" + (f"_{tag}" if tag else "")
    out_dir = RUN / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(feature=feature, w=w, tag=tag, outer=OUTER, points=[N_IN, N_EDGE, N_EDGE, 2 * N_OUT], splits={})
    for split in ("train", "val", "test"):
        archive = ARCHIVES[split]
        index = lines(archive / "index.jsonl")
        truth = labels(split)
        pools, sealed = pool_rows(split)
        items, box_mismatch, p_err, empty = [], 0, 0., 0
        for row in index:
            qid, vid, dur = row["qid"], row["vid"], float(row["duration"])
            with np.load(archive / row["file"]) as b:
                valid = b["valid"].astype(bool)
                memory = b["memory"][valid].astype(np.float32)
                order = np.argsort(b["slot_id"])
                refined, scores = b["refined"][order], b["scores"][order]
            boxes_arch = [discrete(x) for x in cxw_to_xx(refined) * dur]
            if split == "train":
                cands = [(bx, float(p), 0) for bx, p in zip(boxes_arch, scores)] + \
                        [(discrete(g[:2]), float(g[2]), 1) for g in pools[qid]]
            else:
                cands = pools[qid]
                for (bx, p, _), ba, sp in zip(cands[:10], boxes_arch, scores):
                    box_mismatch += bx != ba
                    p_err = max(p_err, abs(p - float(sp)))
            if feature == "memory":
                seq = memory
            else:
                m2d = np.load(M2D_AUDIO / f"{vid}.npz")["features"].astype(np.float32)
                if feature == "m2d":
                    seq = m2d
                else:  # both: memory (256) and M2D (768) side by side on the same 1 Hz frames
                    n = min(len(memory), len(m2d))
                    assert abs(len(memory) - len(m2d)) <= 1, (qid, len(memory), len(m2d))
                    seq = np.concatenate([memory[:n], m2d[:n]], 1)
            segs, masks = zip(*(segments(seq, bx, dur, w, profile) for bx, _, _ in cands))
            text = np.load(TEXT / f"qid{qid}.npz")["last_hidden_state"].astype(np.float32)
            windows = truth[qid]["relevant_windows"]
            target = [max(iou(bx, g) for g in windows) for bx, _, _ in cands]
            empty += max(target) == 0
            items.append(dict(qid=qid, vid=vid, duration=dur, windows=windows,
                              boxes=[bx for bx, _, _ in cands], score=torch.tensor([p for _, p, _ in cands]),
                              source=torch.tensor([s for _, _, s in cands]),
                              segs=torch.from_numpy(np.stack(segs)).half(), segmask=torch.tensor(masks),
                              text=torch.from_numpy(text).half(), iou=torch.tensor(target)))
        path = out_dir / f"{name}_{split}.pt"
        torch.save(items, path)
        info = dict(n=len(items), candidates=sum(len(i["boxes"]) for i in items), zero_iou_queries=empty,
                    sha256=digest(path), archive_index=digest(archive / "index.jsonl"))
        if split != "train":
            info.update(decoder_box_mismatch_vs_sealed=box_mismatch, max_p_diff_vs_sealed=p_err)
            assert box_mismatch == 0 and p_err <= 2e-4, (split, box_mismatch, p_err)
        manifest["splits"][split] = info
        print(split, info, flush=True)
    (out_dir / f"{name}_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
