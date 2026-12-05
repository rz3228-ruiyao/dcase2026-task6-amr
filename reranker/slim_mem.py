"""Lossless slim copy of the detector memories the re-ranker reads, for the teammate data release (CPU, read-only on the caches).

The xfit caches store, per QUERY, the full encoder memory (float32) plus decoder outputs. The re-ranker only reads the memory at
1 Hz (gmem.memories: frames [::stride], centres k + 0.5). This writes, per detector and split, one float32 array per query
(the memory after the stride, exactly as gmem.memories returns it) into OUT/{name}_{split}.npz, keys = qid. The memory is
query-specific (KAIST conditions the audio on the text), so it is kept per query; only the unused 2 Hz frames and the decoder
outputs are dropped; a fold model keeps, on train, only the held-out quarter it is used for. Check: reading back reproduces gmem.memories bit for bit (values and dtype).
Families: K2023f0-3, K2023 (stride 1), RM2023f0-3, RM2023 (stride 2). Splits train / val; test for the fold families only.
Usage: slim_mem.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from gmem import memories, part_of
from xmem import XF

SPLITS = ("train", "val", "test")   # test: fold families only (the 1,185-query pools are rebuilt from them)
FAMS = {**{f"K2023f{k}": 1 for k in range(4)}, "K2023": 1, **{f"RM2023f{k}": 2 for k in range(4)}, "RM2023": 2}


def oof(name):
    """Training queries a fold model is used for in cross-fitting: those of its held-out fold (gmemb.py / bm_hp.py). None = all."""
    if name[-2] != "f":
        return None
    part, _ = part_of("f4")
    trained = set((XF / "folds" / f"train_f{name[-1]}.txt").read_text(encoding="utf8").split())
    return part, int(name[-1]), trained


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, stride in FAMS.items():
        for split in SPLITS:
            if split == "test" and name[-2] != "f":
                continue
            dst = out / f"{name}_{split}.npz"
            fold = oof(name) if split == "train" else None
            if dst.exists():
                with np.load(dst) as z:
                    if fold is None or len(z.files) < 2069:
                        continue                              # done (fold train files hold only the held-out quarter)
            src = XF / "cache" / f"{name}_{split}.pt"
            if fold is None:
                mem = memories(src, stride)
            else:
                part, k, trained = fold
                vid_of = {it["qid"]: it["vid"] for it in torch.load(src, weights_only=False)}
                want = {q for q, v in vid_of.items() if part[v] == k}
                assert want and not (want & trained), name
                mem = memories(src, stride, want)
            tmp = out / f"{name}_{split}.tmp.npz"
            np.savez(tmp, **mem)
            tmp.replace(dst)
            with np.load(dst) as z:
                assert sorted(z.files) == sorted(mem)
                assert all(np.array_equal(z[q], m) and z[q].dtype == m.dtype for q, m in mem.items())
            print(name, split, len(mem), "queries", round(dst.stat().st_size / 1e6), "MB", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
