"""Connect one candidate list to optional refinement and reranking."""
import argparse
import json
from pathlib import Path
import os

import numpy as np
import torch

from reranker.build import rebuild
from reranker.common import ranked_intervals
from reranker.train import score
from dualscale_refiner.refine import refine

ROOT = Path(os.environ.get("DCASE_ROOT", "data"))
FEATURES = ROOT / "assets/castella/m2d2025_f32_v1"


def assemble(rows, split):
    """Use CASTELLA release order. Do not read test labels when building inputs."""
    labels = ROOT / "manifests/official_35fcbaf" / f"castella_{split}_release.jsonl"
    records = {r["qid"]: r for r in rows}
    assert len(records) == len(rows)
    items = []
    for line in labels.read_text(encoding="utf-8-sig").splitlines():
        meta = json.loads(line)
        q, vid = meta["qid"], meta["vid"]
        if q not in records or not (FEATURES / "audio_1hz" / (vid + ".npz")).is_file():
            continue
        if split != "test" and not (FEATURES / "audio_2s_1hz" / (vid + ".npz")).is_file():
            continue
        row = records[q]
        assert row["vid"] == vid and row["duration"] == meta["duration"]
        n = len(row["boxes"])
        assert 10 <= n <= 20 and len(row["scores"]) == n
        with np.load(FEATURES / "text" / f"qid{q}.npz") as f:
            text = torch.from_numpy(f["last_hidden_state"].astype(np.float16))
        item = dict(qid=q, vid=vid, duration=row["duration"], boxes=row["boxes"], text=text,
                    score=torch.tensor(row["scores"], dtype=torch.float32),
                    source=torch.tensor([0]*10 + [1]*(n-10), dtype=torch.long))
        if split != "test":
            item["windows"] = meta["relevant_windows"]
        items.append(item)
    return items


def final_rows(rows, items, scores, learned):
    """Preserve the released baseline for test queries without local audio."""
    ordered = {x["qid"]: ranked_intervals(x, s, learned=learned)
               for x, s in zip(items, scores, strict=True)}
    for row in rows:
        q = row["qid"]
        if q not in ordered:
            ordered[q] = ranked_intervals(row, row["scores"], learned=False)
    return [dict(qid=r["qid"], pred_relevant_windows=ordered[r["qid"]]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="One detector's candidate JSON")
    parser.add_argument("split", choices=("train","val","test"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--memory", type=Path, help="KAIST export with index.jsonl, required for reranking")
    parser.add_argument("--refiner", type=Path, help="Selected refiner best.pth")
    parser.add_argument("--reranker", type=Path, help="Selected reranking best.pth")
    parser.add_argument("--width", type=int, choices=(1,2,4), default=2)
    parser.add_argument("--ablation", choices=("full","inside","zero6"), default="full")
    args = parser.parse_args()
    if (args.reranker or args.ablation != "full" or args.width != 2) and not args.memory:
        parser.error("Reranking needs --memory")
    rows = json.loads(args.candidates.read_text("utf8"))
    items = assemble(rows, args.split)
    expected = {"train":2069, "val":341, "test":1333}[args.split]
    if len(items) != expected:
        raise ValueError(f"Expected {expected} usable queries, got {len(items)}. Check feature availability.")
    if args.split == "test" and len(rows) != 1347:
        raise ValueError("Provide the full released baseline including the 14 fallback queries")
    boxes = refine(items, args.refiner) if args.refiner else None
    if args.memory:
        items = rebuild(items, args.memory, boxes, args.width, args.ablation)
    elif boxes:
        items = [dict(x, boxes=boxes[x["qid"]]) for x in items]
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(items, args.out / (args.split + ".pt"))
    scores = score(items, args.reranker) if args.reranker else [x["score"].tolist() for x in items]
    selected = {x["qid"] for x in items}
    if args.split != "test":
        rows = [r for r in rows if r["qid"] in selected]
    preds = final_rows(rows, items, scores, bool(args.reranker))
    path = args.out / (args.split + "_predictions.jsonl")
    path.write_text("".join(json.dumps(r) + "\n" for r in preds), encoding="utf8")


if __name__ == "__main__":
    main()
