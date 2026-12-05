"""Full fine-token extraction (train 442 + val 170 recordings) with the method chosen in D2 step 0.

Usage: extract_fine.py METHOD KIND   METHOD in {win, chunk}; KIND in {mean, f5}
Writes RUN/features/fine_<METHOD>_<KIND>/<vid>.npz with, per second k (T = int(duration)):
  tokens  [T, 7, 768] float32  CLAP-space column vectors (semantic projection), zero where masked
  offsets [T, 7]      float32  column centre minus k, in [0, 1)
  mask    [T, 7]      bool     column present (chunk mode has 6.25 columns per second)
Each column goes to the second that contains its centre.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from common import RUN, RAW, LABELS, COHORT, save
import d2_probe as probe
import librosa
from portable_m2d import PortableM2D


def main(method, kind):
    out = RUN / f"features/fine_{method}_{kind}"
    out.mkdir(parents=True, exist_ok=True)
    durations = {}
    for split in ("train", "val"):
        for r in probe.lines(LABELS / f"castella_{split}_release.jsonl"):
            durations[r["vid"]] = r["duration"]
    model = PortableM2D(str(probe.CHECKPOINT), flat_features=True).to(probe.DEVICE).eval()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    manifest = {}
    for split in ("train", "val"):
        for row in probe.lines(COHORT / f"{split}_audio.jsonl"):
            vid = row["vid"]
            target = out / (vid + ".npz")
            if not target.exists():
                raw = (RAW / split / (vid + ".wav")).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == row["raw_sha256"], vid
                y, _ = librosa.load(str(RAW / split / (vid + ".wav")), sr=probe.SR, mono=True)
                d = durations[vid]
                t = int(d)
                centres, sets = probe.fine_columns(model, y, method, d)
                vec = sets[kind]
                tokens = np.zeros((t, 7, 768), np.float32)
                offsets = np.zeros((t, 7), np.float32)
                mask = np.zeros((t, 7), bool)
                fill = np.zeros(t, int)
                for c, v in zip(centres, vec):
                    k = int(np.floor(c))
                    if 0 <= k < t and fill[k] < 7:
                        tokens[k, fill[k]], offsets[k, fill[k]], mask[k, fill[k]] = v, c - k, True
                        fill[k] += 1
                assert mask.any(1).all(), vid
                np.savez(target, tokens=tokens, offsets=offsets, mask=mask)
                print(split, vid, t, int(mask.sum()), flush=True)
            manifest[vid] = hashlib.sha256(target.read_bytes()).hexdigest()
    save(RUN / f"features/fine_{method}_{kind}_manifest.json", dict(method=method, kind=kind, files=manifest, n=len(manifest)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
