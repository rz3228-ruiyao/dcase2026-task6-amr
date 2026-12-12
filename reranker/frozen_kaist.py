"""Build Route 1 pools from released KAIST System 3 and one detector's native proposals.

Only the proposals and their scores come from the detector. All four region
vectors use the released 1 Hz encoder archive. Train and validation only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build import segments
from common import ARCHIVES, RUN, digest, iou, lines
from xin import sem_extra

SIZES = {"train": 2069, "val": 341}
MEMORY = "KAIST System 3 released encoder, frozen"
# Frozen image of build.py memory 2.0, then the corresponding native archive index.
RELEASE = {
    "train": ("f1e91d50d90e0bae8897d437d15594e9744f1a99cce4487224a83884e7bf2e75",
              "9b4122e12a82e5346fd288cc4fe16ca8a130decbd0c00cb913946a916bb82f12"),
    "val": ("bee6440e4200b026353b8bdd2b185efcd11890afa9df369eb0511a24ddaeb472",
            "a1d408114f031d3dc31ff9db1166af73617b431b0b97eeb6ec649897e2da3c66"),
}


def combine(item, proposals, memory, features):
    assert item["vid"] == proposals["vid"]
    rows = proposals["pred_relevant_windows"]
    assert len(rows) == 10 and all(s == int(s) and e == int(e) for s, e, _ in rows)
    assert torch.all((item["source"] == 0) | (item["source"] == 1))
    boxes = [[int(s), int(e)] for s, e, _ in rows]
    vec, mask = zip(*(segments(memory, box, item["duration"], 2.0) for box in boxes))
    targets = [max(iou(box, gold) for gold in item["windows"]) for box in boxes]
    data = dict(item, boxes=item["boxes"] + boxes,
                score=torch.cat([item["score"], item["score"].new_tensor([r[2] for r in rows])]),
                source=torch.cat([item["source"], item["source"].new_full((10,), 2)]),
                segs=torch.cat([item["segs"], torch.from_numpy(np.stack(vec)).half()]),
                segmask=torch.cat([item["segmask"], torch.tensor(mask)]),
                iou=torch.cat([item["iou"], item["iou"].new_tensor(targets)]))
    data["extra"] = sem_extra(data, features)
    n = len(data["boxes"])
    assert data["segs"].shape == (n, 4, 256) and data["extra"].shape == (n, 6)
    assert all(torch.isfinite(data[k]).all() for k in ("score", "segs", "iou", "extra"))
    return data


def save(items, dest, prefix, split, meta):
    path = dest / f"{prefix}_{split}.pt"
    tmp = path.with_suffix(".pt.part")
    torch.save(items, tmp)
    tmp.replace(path)
    info = dict(meta, prefix=prefix, count=len(items), sha256=digest(path))
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf8")
    tmp.replace(path.with_suffix(".json"))
    print(prefix, split, len(items), info["sha256"], flush=True)


def build(det, cache, out, split):
    torch.set_num_threads(1)
    dest = out / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    seal = json.loads((cache / f"{det}_seal.json").read_text("utf8"))
    native = cache / f"{det}_{split}_native.jsonl"
    assert seal["arm"] == det and seal["splits"][split]["n"] == SIZES[split]
    assert digest(native) == seal["splits"][split]["native_sha256"]
    records = lines(native)
    nat = {r["qid"]: r for r in records}
    assert len(nat) == len(records) == SIZES[split]
    base = RUN / "inputs" / f"memory_w2.0_{split}.pt"
    archive = ARCHIVES[split]
    assert (digest(base), digest(archive / "index.jsonl")) == RELEASE[split]
    index = {r["qid"]: r for r in lines(archive / "index.jsonl")}
    items, features = [], {}
    for item in torch.load(base, map_location="cpu", weights_only=False):
        qid = item["qid"]
        if qid not in nat:
            continue
        rec = index[qid]
        path = archive / rec["file"]
        assert rec["vid"] == item["vid"] and digest(path) == rec["sha256"], qid
        with np.load(path) as z:
            memory = z["memory"][z["valid"].astype(bool)].astype(np.float32)
        items.append(combine(item, nat[qid], memory, features))
    assert len(items) == len(nat) and {x["qid"] for x in items} == set(nat)
    meta = dict(memory=MEMORY, folded=False, split=split, detector=det, source_id=2,
                base_sha256=RELEASE[split][0], archive_index=RELEASE[split][1],
                native_sha256=digest(native), detector_sha256=seal["weight_sha"],
                builder_sha256=digest(__file__), regions=4, extra="six")
    save(items, dest, "KA_" + det, split, meta)
    if det.startswith("RM2023"):
        # Keep candidate order, parameter count and RNG consumption identical.
        for item in items:
            item["extra"].zero_()
        save(items, dest, "KA_no6_" + det, split, dict(meta, extra="zeroed"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--det", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=SIZES)
    args = parser.parse_args()
    for split in ([args.split] if args.split else SIZES):
        build(args.det, args.cache, args.out, split)
