"""Shared paths, candidate pools, export and scoring for the learned re-ranker (改动 1)."""
import os
import hashlib
import json
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
RUN = ROOT / "runs/rerank_v2"
LABELS = ROOT / "manifests/official_35fcbaf"
M2D_AUDIO = ROOT / "assets/nthu_staging/castella/M2D_audio"
TEXT = ROOT / "assets/castella/m2d2025_f32_v1/text"
ARCHIVES = {
    "train": ROOT / "runs/full_version/released/train_native",
    "val": ROOT / "runs/native/O23/2023/v1/nthu_audio_local_text_cuda352",
    "test": ROOT / "runs/single_session/Q1_devtest_frozen_2023/native",
}
# Sealed pools with decoder [slot, start, end, p, p*sqrt(q)] and green [start, end, score] in native integer seconds.
POOLS = {
    "val": ROOT / "runs/full_combination/released/val/predictions.jsonl",
    "test": ROOT / "released_inputs/test_predictions.jsonl",
}
GREEN_TRAIN = RUN / "green_train.jsonl"


def lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf8").splitlines() if l.strip()]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def labels(split):
    return {r["qid"]: r for r in lines(LABELS / f"castella_{split}_release.jsonl")}


def discrete(span):
    # Native KAIST export: four decimals, clip to 0-300 s, round to whole seconds.
    values = np.array([float(f"{v:.4f}") for v in span], dtype=np.float32)
    return np.rint(values.clip(0, 300)).astype(int).tolist()


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.


def hit(window, truth):
    a, b = window[:2]
    for c, d in truth:
        inter = max(0, min(b, d) - max(a, c))
        union = max(b, d) - min(a, c)
        if union > 0 and 10 * inter >= 7 * union:
            return True
    return False


def top10(scores):
    """Stable descending order: candidate index order breaks ties (decoder slots 0-9 before green)."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])[:10]


def evaluate(items, scores, with_map=False):
    """items: list of dicts with boxes, windows; scores: list of per-candidate score lists."""
    first = oracle = cover = 0
    per = []
    for it, s in zip(items, scores):
        order = top10(list(s))
        good = [hit(b, it["windows"]) for b in it["boxes"]]
        f = int(good[order[0]])
        first += f
        oracle += int(any(good[i] for i in order))
        cover += int(any(good))
        per.append(dict(qid=it["qid"], vid=it["vid"], first=f, oracle=int(any(good[i] for i in order)),
                        winner=order[0], winner_source=int(it["source"][order[0]])))
    out = dict(n=len(items), first=first, r1=100 * first / len(items), top10=oracle, pool_cover=cover)
    if with_map:
        out["mAP"] = official_map(items, scores)
    return out, per


def official_map(items, scores):
    import sys
    sys.path.insert(0, str(TASK / "upstream/kaist/src"))
    from standalone_eval.eval import compute_mr_ap
    preds, gts = [], []
    for it, s in zip(items, scores):
        order = top10(list(s))
        preds.append(dict(qid=it["qid"], pred_relevant_windows=[[*it["boxes"][i], float(f"{float(s[i]):.4f}")] for i in order]))
        gts.append(dict(qid=it["qid"], relevant_windows=it["windows"]))
    return compute_mr_ap(preds, gts, num_workers=1)["average"]
