"""Fit Q1 on frozen F1 proposals. Keep the published proposal geometry and slot IDs."""
import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_split(folder, annotation, qids=None):
    index = rows(folder / "index.jsonl")
    if qids is not None:
        allowed = set(qids.read_text(encoding="utf-8-sig").splitlines())
        index = [r for r in index if str(r["qid"]) in allowed]
        if len(index) != len(allowed):
            raise ValueError("Frozen population does not match available F1")
    index_sha = hashlib.sha256((folder / "index.jsonl").read_bytes()).hexdigest()
    all_truth = {str(r["qid"]): r for r in rows(annotation)}
    if not index or len({r["qid"] for r in index}) != len(index):
        raise ValueError("empty or duplicate qids in proposal index")
    features, fg, targets, predictions = [], [], [], []
    for item in index:
        gt = all_truth[str(item["qid"])]
        if (gt["vid"], gt["duration"]) != (item["vid"], item["duration"]):
            raise ValueError(f"annotation mismatch {item['qid']}")
        duration = gt["duration"]
        with np.load(folder / item["file"]) as data:
            h = data["h"]
            score = data["scores"].copy()
            cw = data["refined"]
            xx = np.column_stack((cw[:, 0] - cw[:, 1]/2, cw[:, 0] + cw[:, 1]/2)) * duration
            valid = data["valid"].astype(bool)
            memory = data["memory"][valid]
            centers = data["centers"]
            if len(centers) != len(memory) or len(centers) == 0 or h.shape != (10, 256):
                raise ValueError(f"unexpected F1 shape {item['qid']}")
            left, right = xx.T[:, :, None]
            inside = (left <= centers) & (centers < right)
            outside = (~inside) & (left - 10 <= centers) & (centers < right + 10)
            positive = inside.astype(np.float32) @ memory / np.maximum(1, inside.sum(1, keepdims=True))
            negative = outside.astype(np.float32) @ memory / np.maximum(1, outside.sum(1, keepdims=True))
            # One 256-d input per frozen slot, incorporating its local context.
            features.append((h + positive - negative).astype(np.float32))
        frozen = np.asarray([[float(f"{x:.4f}") for x in pair] for pair in xx], dtype=np.float32)
        frozen = np.rint(frozen.clip(0, duration)).astype(int)
        truth = np.asarray(gt["relevant_windows"])
        inter = (np.minimum(frozen[:, 1, None], truth[:, 1]) -
                 np.maximum(frozen[:, 0, None], truth[:, 0])).clip(min=0)
        union = frozen[:, 1, None] - frozen[:, 0, None] + truth[:, 1] - truth[:, 0] - inter
        label = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union>0).max(axis=1)
        fg.append(score)
        targets.append(label)
        predictions.append(dict(qid=gt["qid"], query=gt["query"], vid=gt["vid"], spans=frozen.tolist()))
    return (torch.from_numpy(np.stack(features)), np.stack(fg), np.stack(targets), predictions,
            {"annotation_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
             "index_sha256": index_sha, "queries": len(index), "population": len(all_truth),
             "recordings": len({r["vid"] for r in index})})


def ranked(fg, quality, beta, target):
    score = fg * np.power(quality, beta)
    order = np.argsort(-score, axis=1, kind="stable")
    hit = target[np.arange(len(order)), order[:, 0]] >= .7
    return int(hit.sum()), order, score


def export(path, predictions, order, scores):
    with path.open("x", encoding="utf-8") as f:
        for pred, slots, values in zip(predictions, order, scores):
            row = {key: pred[key] for key in ("qid", "query", "vid")}
            row["rank_to_slot"] = slots.tolist()
            row["pred_relevant_windows"] = [pred["spans"][i] + [float(values[i])] for i in slots]
            f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for key in ("train", "val", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/manifests/official_35fcbaf"))
    parser.add_argument("--train-qids", type=Path)
    parser.add_argument("--val-qids", type=Path)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    start = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(3)
    train = read_split(args.train, args.labels / "castella_train_release.jsonl", args.train_qids)
    val = read_split(args.val, args.labels / "castella_val_release.jsonl", args.val_qids)
    if {r["vid"] for r in train[3]} & {r["vid"] for r in val[3]}:
        raise ValueError("train/validation overlap")
    x, y = train[0].to(args.device), torch.from_numpy(train[2]).float().to(args.device)
    vx, fg, target, predictions, coverage = val
    vx = vx.to(args.device)
    model = nn.Sequential(nn.LayerNorm(256, elementwise_affine=False), nn.Linear(256, 64), nn.ReLU(),
                          nn.Linear(64, 1)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    args.out.mkdir(parents=True, exist_ok=False)
    base, slots, scores = ranked(fg, np.ones_like(fg), 0, target)
    export(args.out / "fixed_preds.jsonl", predictions, slots, scores)
    best = -1
    best_epoch = best_beta = None
    with (args.out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            total = 0.
            model.train()
            for idx in torch.randperm(len(x), device=args.device).split(args.batch):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(model(x[idx]).squeeze(-1), y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), .1)
                optimizer.step()
                total += loss.item() * len(idx)
            model.eval()
            with torch.inference_mode():
                quality = model(vx).squeeze(-1).sigmoid().cpu().numpy()
            hits = {}
            for beta in (.5, 1.):
                hit, slots, scores = ranked(fg, quality, beta, target)
                hits[str(beta)] = hit
                if hit > best:
                    best, best_epoch, best_beta = hit, epoch, beta
                    torch.save({"model": model.state_dict(), "epoch": epoch, "beta": beta}, args.out/"best.tmp")
                    os.replace(args.out/"best.tmp", args.out/"best.pth")
                    export(args.out/"preds.tmp", predictions, slots, scores)
                    os.replace(args.out/"preds.tmp", args.out/"val_preds.jsonl")
            log.write(json.dumps(dict(epoch=epoch, loss=total/len(x), hits=hits))+"\n")
            log.flush()
    result = dict(experiment="Q1", seed=args.seed, device=str(x.device), epochs=args.epochs, best_epoch=best_epoch,
                  beta=best_beta, train=train[4], val=coverage, baseline_hits=base, hits=best,
                  oracle_hits=int((target.max(1)>=.7).sum()), seconds=time.monotonic()-start)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
