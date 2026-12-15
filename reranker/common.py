"""Per-query validation and stable interval ordering."""
import hashlib
from pathlib import Path
import torch

TASK = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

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
    """Stable descending order: candidate index order breaks ties (decoder slots 0-9 before saliency)."""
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

def dedup(it, s):
    order = sorted(range(len(s)), key=lambda i: -s[i])
    seen, keep = set(), []
    for i in order:
        k = (float(it["boxes"][i][0]), float(it["boxes"][i][1]))
        if k not in seen:
            seen.add(k); keep.append(i)
    keep.sort()
    return dict(it, boxes=[it["boxes"][i] for i in keep], source=it["source"][torch.tensor(keep)]), [s[i] for i in keep]


def ranked_intervals(item, scores, *, learned):
    """Remove duplicate endpoints only for learned reranking, then truncate."""
    if learned:
        item, scores = dedup(item, scores)
    return [[*item['boxes'][i], float(scores[i])] for i in top10(scores)]
