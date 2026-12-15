"""Pointwise IoU supervision with one query and all its candidate intervals per item."""
import argparse
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .common import digest, evaluate

def scalars(it, use_p):
    b = torch.tensor(it["boxes"], dtype=torch.float32)
    d = float(it["duration"])
    length = (b[:, 1] - b[:, 0]).clamp(min=0)
    p = it["score"].clamp(1e-6, 1 - 1e-6)
    logit = torch.log(p / (1 - p)) / 10 if use_p else torch.zeros_like(p)
    return torch.stack([b[:, 0] / d, b[:, 1] / d, length / d, torch.log1p(length) / math.log(301.), logit], 1)


def collate(batch, use_p, device):
    n = max(len(it["boxes"]) for it in batch)
    L = max(len(it["text"]) for it in batch)
    B, K, D = len(batch), batch[0]["segs"].shape[-2], batch[0]["segs"].shape[-1]
    segs = torch.zeros(B, n, K, D); segmask = torch.zeros(B, n, K, dtype=torch.bool)
    E = batch[0]["extra"].shape[-1] if "extra" in batch[0] else 0      # optional extra per-candidate scalars
    scal = torch.zeros(B, n, 5 + E); src = torch.zeros(B, n, dtype=torch.long); cmask = torch.zeros(B, n, dtype=torch.bool)
    iou = torch.zeros(B, n); text = torch.zeros(B, L, 768); tmask = torch.zeros(B, L, dtype=torch.bool)
    for i, it in enumerate(batch):
        k = len(it["boxes"])
        segs[i, :k] = it["segs"].float(); segmask[i, :k] = it["segmask"]
        scal[i, :k] = torch.cat([scalars(it, use_p), it["extra"]], 1) if E else scalars(it, use_p); src[i, :k] = it["source"]; cmask[i, :k] = True; iou[i, :k] = it["iou"]
        text[i, :len(it["text"])] = it["text"].float(); tmask[i, :len(it["text"])] = True
    return [x.to(device) for x in (segs, segmask, scal, src, cmask, text, tmask, iou)]


class Cross(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.att = nn.MultiheadAttention(d, 4, dropout=.1, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(.1), nn.Linear(2 * d, d))

    def forward(self, q, t, tmask):
        q = self.n1(q + self.att(q, t, t, key_padding_mask=~tmask, need_weights=False)[0])
        return self.n2(q + self.ff(q))


class ReRanker(nn.Module):
    def __init__(self, D, d=128, layers=1, text=True, setattn=True, K=4, nsrc=3, E=6):
        super().__init__()
        self.K = K
        self.seg = nn.Sequential(nn.Linear(D, d), nn.LayerNorm(d))
        self.segtype = nn.Parameter(torch.randn(K, d) * .02)
        self.empty = nn.Parameter(torch.zeros(d))
        self.txt = nn.Sequential(nn.Linear(768, d), nn.LayerNorm(d)) if text else None
        self.cross = nn.ModuleList([Cross(d) for _ in range(layers)]) if text else None
        self.cand = nn.Sequential(nn.Linear(K * d + 5 + E, d), nn.GELU(), nn.LayerNorm(d))
        self.src = nn.Embedding(nsrc, d)
        nn.init.zeros_(self.src.weight)                       # source embedding starts at zero
        self.set = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, .1, batch_first=True), layers) \
            if setattn else None
        self.out = nn.Linear(d, 1)

    def forward(self, segs, segmask, scal, src, cmask, text, tmask):
        B, N = segs.shape[:2]
        x = self.seg(segs)
        x = torch.where(segmask[..., None], x, self.empty.expand_as(x)) + self.segtype
        if self.cross is not None:
            t = self.txt(text)
            x = x.reshape(B, N * self.K, -1)
            for layer in self.cross:
                x = layer(x, t, tmask)
            x = x.reshape(B, N, self.K, -1)
        c = self.cand(torch.cat([x.flatten(2), scal], -1)) + self.src(src)
        if self.set is not None:
            c = self.set(c, src_key_padding_mask=~cmask)
        return self.out(c).squeeze(-1).masked_fill(~cmask, float("-inf"))


def loss_fn(logits, iou, cmask):
    z = logits.masked_fill(~cmask, 0)
    return F.binary_cross_entropy_with_logits(z[cmask], iou[cmask])


@torch.no_grad()

def predict(model, items, args, device):
    model.eval()
    scores = []
    for i in range(0, len(items), 64):
        batch = items[i:i + 64]
        segs, segmask, scal, src, cmask, text, tmask, _ = collate(batch, not args.no_p, device)
        out = model(segs, segmask, scal, src, cmask, text, tmask).cpu()
        scores += [out[j, :len(it["boxes"])].tolist() for j, it in enumerate(batch)]
    return scores


def write(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf8")


def fit(train, val, out, seed):
    out.mkdir(exist_ok=True, parents=True)
    # The archived checkpoints reserve three embedding rows. Only IDs 0 and 1 are used.
    args = SimpleNamespace(seed=seed, d=128, layers=1, no_text=False, no_set=False,
                           no_p=False, epochs=20, batch=32, lr=1e-4, source_count=3)
    write(out / "config.json", vars(args))
    assert all(int(x["source"].max()) < 2 for x in train + val)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nsrc = max(2, 1 + max(int(it["source"].max()) for it in train + val))
    if args.source_count is not None:
        assert args.source_count >= nsrc
        nsrc = args.source_count
    model = ReRanker(train[0]["segs"].shape[-1], args.d, args.layers, not args.no_text, not args.no_set,
                     K=train[0]["segs"].shape[-2], nsrc=nsrc,
                     E=train[0]["extra"].shape[-1] if "extra" in train[0] else 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(args.seed)
    best, curve, t0 = None, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train))); rng.shuffle(order)
        total = 0.
        for i in range(0, len(order), args.batch):
            segs, segmask, scal, src, cmask, text, tmask, iou = collate([train[j] for j in order[i:i + args.batch]],
                                                                       not args.no_p, device)
            loss = loss_fn(model(segs, segmask, scal, src, cmask, text, tmask), iou, cmask)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += float(loss) * len(cmask)
        scores = predict(model, val, args, device)
        m, _ = evaluate(val, scores)
        curve.append(dict(epoch=epoch, loss=total / len(train), **m))
        print(json.dumps(curve[-1]), flush=True)
        if best is None or m["first"] > best["first"]:            # earliest best
            best = dict(epoch=epoch, **m)
            torch.save(model.state_dict(), out / "best.pth")
            write(out / "val_scores.json", dict(epoch=epoch, qids=[it["qid"] for it in val], scores=scores))
    model.load_state_dict(torch.load(out / "best.pth", weights_only=True))
    scores = predict(model, val, args, device)
    best_full, per = evaluate(val, scores, with_map=True)
    assert best_full["first"] == best["first"]
    summary = dict(best_epoch=best["epoch"], val=best_full, train_queries=len(train), seconds=time.time() - t0, device=device,
                   weights_sha256=digest(out / "best.pth"))
    (out / "val_per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per), encoding="utf8")
    (out / "curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in curve), encoding="utf8")
    write(out / "summary.json", summary)
    return summary


def score(items, checkpoint, device="cpu"):
    model = ReRanker(256, K=4, nsrc=3, E=6).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return predict(model, items, SimpleNamespace(no_p=False), device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Folder containing train.pt and val.pt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()
    def split(name):
        return torch.load(args.inputs / (name + ".pt"), map_location="cpu", weights_only=True)
    fit(split("train"), split("val"), args.output, args.seed)
