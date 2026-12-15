"""Sample frozen KAIST memory and compute the six additional features."""
import os
import numpy as np
import torch
from .common import iou

OUTER = 10.0
N_IN, N_EDGE, N_OUT = 8, 4, 4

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


def segments(seq, box, duration, w):
    s, e = map(float, box)
    width = float(w)
    parts = [grid(s, e, N_IN), grid(s - width, s + width, N_EDGE), grid(e - width, e + width, N_EDGE),
             grid(s - width - OUTER, s - width, N_OUT) + grid(e + width, e + width + OUTER, N_OUT)]
    vecs, mask = [], []
    for p in parts:
        v = sample(seq, p, duration)
        mask.append(v is not None)
        vecs.append(v if v is not None else np.zeros(seq.shape[1]))
    return np.stack(vecs), mask

FEAT = os.environ.get("DCASE_ROOT", "data") + "/assets/castella/m2d2025_f32_v1"


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-8)


def frames(box, n):
    s, e = int(box[0]), int(box[1])
    s, e = max(0, min(s, n - 1)), max(1, min(e, n))
    return slice(s, max(e, s + 1))


def novelty(u):
    n = len(u)
    out = np.zeros(n + 1, np.float32)
    for t in range(n + 1):
        a, b = u[max(0, t - 2):t], u[t:min(n, t + 2)]
        if len(a) and len(b):
            out[t] = 1 - float(unit(a.mean(0)) @ unit(b.mean(0)))
    return zs(out)


def sem_extra(it, cache):
    vid = it["vid"]
    if vid not in cache:
        wide = f"{FEAT}/audio_2s_1hz/{vid}.npz"
        if not os.path.isfile(wide):
            wide = f"{FEAT}_testtime/audio_2s_1hz/{vid}.npz"
        two = unit(np.load(wide)["features"].astype(np.float32))
        one = unit(np.load(f"{FEAT}/audio_1hz/{vid}.npz")["features"].astype(np.float32))
        cache.clear(); cache[vid] = (two, novelty(one))
    two, nov = cache[vid]
    text = unit(np.load(f"{FEAT}/text/qid{it['qid']}.npz")["last_hidden_state"][0].astype(np.float32))
    c = zs(two @ text)
    n = len(c)
    rows = []
    for box in it["boxes"]:
        f = frames(box, n)
        inside = c[f]
        left, right = c[max(0, f.start - 10):f.start], c[f.stop:f.stop + 10]
        outside = np.concatenate([left, right])
        m = float(inside.mean())
        rows.append([m, float(inside.max()), m - (float(outside.mean()) if len(outside) else 0.), float((c < m).mean()),
                     float(nov[min(int(box[0]), len(nov) - 1)]), float(nov[min(int(box[1]), len(nov) - 1)])])
    return torch.tensor(rows, dtype=torch.float32)

def make_features(it, boxes, memory, cache, width=2, ablation='full'):
    if width not in (1, 2, 4):
        raise ValueError("Select an edge half-width of 1, 2 or 4 seconds")
    vec, mask = zip(*(segments(memory, b, it['duration'], width) for b in boxes))
    extra = sem_extra(dict(it, boxes=boxes), cache)
    segmask = torch.tensor(mask)
    if ablation == 'inside':
        segmask = segmask & torch.tensor([True, False, False, False])
    elif ablation == 'zero6':
        extra = torch.zeros_like(extra)
    elif ablation != 'full':
        raise ValueError(ablation)
    # Labels are used only in the training loss and validation metrics.
    truth = it.get('windows', [])
    targets = [max((iou(b, w) for w in truth), default=0.) for b in boxes]
    return dict(segs=torch.from_numpy(np.stack(vec)).half(), segmask=segmask,
                extra=extra, iou=torch.tensor(targets, dtype=torch.float32))


def rebuild(items, archive, refined=None, width=2, ablation='full'):
    """Recompute regions, auxiliary features and targets after moving endpoints."""
    import json
    index = {r['qid']: r for r in map(json.loads, (archive/'index.jsonl').read_text('utf8').splitlines())}
    cache, result = {}, []
    for item in items:
        q = item['qid']
        row = index[q]
        assert row['vid'] == item['vid']
        with np.load(archive / row['file']) as f:
            memory = f['memory'][f['valid'].astype(bool)].astype(np.float32)
        boxes = item['boxes'] if refined is None else refined[q]
        assert len(boxes) == len(item['boxes'])
        result.append(dict(item, boxes=boxes, **make_features(item, boxes, memory, cache, width, ablation)))
    return result
