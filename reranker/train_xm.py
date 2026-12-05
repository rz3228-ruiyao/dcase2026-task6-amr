"""train.py with validation / test scored as the mean logit over the 4 fold-memory versions (pre-registered 11/29). train.py is
not modified.

Usage: train_xm.py --versions PREFIX <train.py arguments>
PREFIX_{val,test}_v{0..3}.pt must exist (xmem.py). train.py loads its usual --inputs files (val / test = hard links to v0);
whenever train.predict is called on the loaded val (or test) list, it is called on each version and the logits are averaged.
Boxes, qids and order must be identical across versions. Writes <run>/versions.json.
Self-check mode: --versions-self-check makes all 4 versions the v0 list (must reproduce plain train.py on that input).
"""
import json
import sys

import numpy as np
import torch

import train as T
from common import RUN, digest

argv = sys.argv[1:]
i = argv.index("--versions"); PREFIX = argv[i + 1]; del argv[i:i + 2]
SELF = "--versions-self-check" in argv
if SELF:
    argv.remove("--versions-self-check")
name = argv[argv.index("--name") + 1]
sys.argv = [T.__file__] + argv

_load, _predict = T.load, T.predict
versions = {}           # id(list returned to train.py) -> [v0, v1, v2, v3]


def load(feature, w, split, sources, prefix=None):
    items = _load(feature, w, split, sources, prefix)
    if split in ("val", "test"):
        vs = [items if (SELF or k == 0) else torch.load(RUN / "inputs" / f"{PREFIX}_{split}_v{k}.pt", weights_only=False)
              for k in range(4)]
        for v in vs[1:]:
            assert [it["qid"] for it in v] == [it["qid"] for it in items]
            assert all(a["boxes"] == b["boxes"] for a, b in zip(v, items))
        versions[id(items)] = vs
    return items


def predict(model, items, args, device):
    vs = versions.get(id(items))
    if vs is None:
        return _predict(model, items, args, device)
    runs = [_predict(model, v, args, device) for v in vs]
    return [np.mean([r[j] for r in runs], 0).tolist() for j in range(len(items))]


T.load, T.predict = load, predict
T.main()
(RUN / "runs" / name / "versions.json").write_text(json.dumps(dict(prefix=PREFIX, self_check=SELF, code_sha256=digest(__file__),
                                                                  files={} if SELF else {k: digest(RUN / "inputs" / f"{PREFIX}_val_v{k}.pt") for k in range(4)}),
                                                             indent=1), encoding="utf8")
