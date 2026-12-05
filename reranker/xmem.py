"""Cross-fitted encoder memory for the re-ranker (CPU). Pre-registered 11/29 (shared notes, "交叉拟合记忆").

The W2023 family (BiGRU, 2 s window) caches already hold every query's encoder memory (1 Hz, centres k + 0.5, 256-d):
  full model  full_version/cache/W2023_{split}.pt
  fold models rerank_v2/xfit/cache/W2023f{k}_{split}.pt   (W2023f{k} trained on xfit/folds/train_f{k}.txt, i.e. without fold k)
Candidates, scores, sources, text and the 6 RR3sem scalars are pool3sem's; only the 4 segments are re-read
(build.segments, w = 2.0) from the new memory. segmask must equal pool3sem's.
Outputs (RUN/inputs):
  pool3semwm_{train,val,test}       memory of the full W2023 (in-sample on train)
  pool3semxm_train                  query in fold k <- W2023f{k} (never saw that recording)
  pool3semxmin_train                query in fold k <- W2023f{(k + 1) % 4} (saw it)
  pool3semxm_{val,test}_v{k}        memory of W2023f{k}, k = 0..3 (scored separately, logits averaged by train_xm.py)
  pool3semxm_{val,test}, pool3semxmin_{val,test}   hard links to _v0 (what train.py loads; train_xm.py adds v1..v3)
  xmem_manifest.json
"""
import json
import os

from pathlib import Path

import numpy as np
import torch

from build import segments
from common import RUN, digest

FV = os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/full_version/cache"
XF = RUN / "xfit"
SPLITS = ("train", "val", "test")


def memories(path, want=None):
    slim = Path(path).parent.parent / "mem" / (Path(path).stem + ".npz")
    if not Path(path).exists() and slim.exists():   # data release: per-query memory already at 1 Hz (slim_mem.py)
        with np.load(slim) as z:
            return {q: z[q] for q in z.files if want is None or q in want}
    out = {}
    for it in torch.load(path, weights_only=False):
        if want is not None and it["qid"] not in want:
            continue
        c = it["centers"].numpy()
        assert np.allclose(c, np.arange(len(c)) + 0.5), (path, it["qid"])
        out[it["qid"]] = it["memory"].numpy().astype(np.float32)
    return out


def reread(it, mem):
    segs, masks = zip(*(segments(mem, b, it["duration"], 2.0) for b in it["boxes"]))
    masks = torch.tensor(masks)
    assert torch.equal(masks, it["segmask"]), it["qid"]
    return dict(it, segs=torch.from_numpy(np.stack(segs)).half(), segmask=masks)


def save(items, name, man):
    path = RUN / "inputs" / f"{name}.pt"
    torch.save(items, path)
    man["files"][name] = dict(n=len(items), sha256=digest(path))
    print(name, len(items), flush=True)


def link(src, dst, man):
    s, d = RUN / "inputs" / f"{src}.pt", RUN / "inputs" / f"{dst}.pt"
    if d.exists():
        d.unlink()
    os.link(s, d)
    man["files"][dst] = dict(link_to=src, sha256=digest(d))


def main():
    folds = json.loads((XF / "folds.json").read_text(encoding="utf8"))
    fold_of = folds["fold_of_vid"]
    trained = {k: set((XF / "folds" / f"train_f{k}.txt").read_text(encoding="utf8").split()) for k in range(4)}
    man = dict(code_sha256=digest(__file__), folds_sha256=folds["sha256"], files={},
               sources=dict(full=f"{FV}/W2023_*.pt", folds=str(XF / "cache/W2023f{k}_*.pt")))
    base = {sp: torch.load(RUN / "inputs" / f"pool3sem_{sp}.pt", weights_only=False) for sp in SPLITS}
    # reference: full W2023 memory everywhere
    for sp in SPLITS:
        mem = memories(f"{FV}/W2023_{sp}.pt")
        save([reread(it, mem[it["qid"]]) for it in base[sp]], f"pool3semwm_{sp}", man)
    # train: out-of-fold and in-sample fold memories
    tr = base["train"]
    fold = {it["qid"]: int(fold_of[it["vid"]]) for it in tr}
    oof, ins = {}, {}
    for k in range(4):
        need_oof = {q for q, f in fold.items() if f == k}
        need_ins = {q for q, f in fold.items() if (f + 1) % 4 == k}
        assert not (need_oof & trained[k]) and need_ins <= trained[k], k      # k never saw its OOF queries, saw the others
        mem = memories(XF / "cache" / f"W2023f{k}_train.pt", need_oof | need_ins)
        for it in tr:
            if it["qid"] in need_oof:
                oof[it["qid"]] = reread(it, mem[it["qid"]])
            if it["qid"] in need_ins:
                ins[it["qid"]] = reread(it, mem[it["qid"]])
        del mem
        print("fold", k, len(need_oof), len(need_ins), flush=True)
    save([oof[it["qid"]] for it in tr], "pool3semxm_train", man)
    save([ins[it["qid"]] for it in tr], "pool3semxmin_train", man)
    man["train_fold_sizes"] = {k: sum(f == k for f in fold.values()) for k in range(4)}
    # val / test: one version per fold model
    for sp in ("val", "test"):
        for k in range(4):
            mem = memories(XF / "cache" / f"W2023f{k}_{sp}.pt")
            save([reread(it, mem[it["qid"]]) for it in base[sp]], f"pool3semxm_{sp}_v{k}", man)
        link(f"pool3semxm_{sp}_v0", f"pool3semxm_{sp}", man)
        link(f"pool3semxm_{sp}_v0", f"pool3semxmin_{sp}", man)
    (RUN / "inputs" / "xmem_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
