"""Learned listwise re-ranker over the KAIST System 3 candidate pool (改动 1). KAIST frozen; inputs from build.py.

Examples:
  train.py --name RR0_s2023 --seed 2023                         MVP: memory, w=2, orange+green, d=128, 1+1 layers
  train.py --name E0_check --score-only                          no training: rank by raw score -> must equal E0
Variants: --sources o|g|og  --feature memory|m2d  --w 1|2|4|adapt  --d 64 --layers 2
          --no-text  --no-set  --no-p  --pointwise
Selection: earliest epoch with the best development-validation R1@0.7 (352 queries).
Test (1,347) is scored only with --final, for a locked configuration; predictions are sealed before scoring.
"""
import argparse
import json
import math
import random
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import RUN, digest, evaluate


def load(feature, w, split, sources, prefix=None):
    # prefix overrides the input name, e.g. memory_w2.0_prof (inside thirds) or memory_w2.0_bv2023 (edge variants)
    items = torch.load(RUN / "inputs" / f"{prefix or f'{feature}_w{w}'}_{split}.pt", weights_only=False)
    if sources != "og":
        keep_src = 0 if sources == "o" else 1
        out = []
        for it in items:
            k = (it["source"] == keep_src).nonzero().squeeze(1)
            if len(k) == 0:
                k = torch.arange(len(it["boxes"]))[:1]
            it = dict(it, boxes=[it["boxes"][i] for i in k.tolist()], score=it["score"][k], source=it["source"][k],
                      segs=it["segs"][k], segmask=it["segmask"][k], iou=it["iou"][k])
            out.append(it)
        items = out
    return items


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
    def __init__(self, D, d=128, layers=1, text=True, setattn=True, K=4, nsrc=2, E=0):
        # K segments per candidate (4 by default, 7 with inside thirds); nsrc = 2 sources, 3 when edge variants exist.
        # With the defaults every parameter and random draw is the same as before.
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


def loss_fn(logits, iou, cmask, tau, pointwise):
    if pointwise:
        z = logits.masked_fill(~cmask, 0)
        return F.binary_cross_entropy_with_logits(z[cmask], iou[cmask])
    keep = iou.max(1).values > 0                                  # skip queries whose candidates all have IoU 0
    if not keep.any():
        return logits.sum() * 0
    target = (iou / tau).masked_fill(~cmask, float("-inf")).softmax(1)
    logp = logits.log_softmax(1).masked_fill(~cmask, 0)
    return -(target * logp).sum(1)[keep].mean()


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--feature", default="memory"); ap.add_argument("--w", default="2.0")
    ap.add_argument("--sources", default="og", choices=("o", "g", "og"))
    ap.add_argument("--seed", type=int, default=2023); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--tau", type=float, default=.1)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--inputs", default=None, help="input name prefix, overrides --feature/--w")
    for flag in ("no-text", "no-set", "no-p", "pointwise", "score-only", "final"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--source-count", type=int, default=None, help="reserve source embeddings for paired candidate subsets")
    args = ap.parse_args()
    out = RUN / "runs" / args.name
    out.mkdir(parents=True, exist_ok=False)
    write(out / "config.json", vars(args) | dict(utc=datetime.now(timezone.utc).isoformat(),
                                                 code_sha256=digest(__file__)))
    val = load(args.feature, args.w, "val", args.sources, args.inputs)

    if args.score_only:
        # RR-check-B: the pipeline ranked by the raw score only must reproduce the author pool (E0).
        res = {}
        for split in ("val", "test"):
            items = val if split == "val" else load(args.feature, args.w, "test", args.sources, args.inputs)
            res[split], _ = evaluate(items, [it["score"].tolist() for it in items], with_map=True)
        write(out / "metrics.json", res)
        print(json.dumps(res))
        return

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = load(args.feature, args.w, "train", args.sources, args.inputs)
    if args.train_frac < 1:
        # Learning curve: keep a fraction of training recordings (not queries). One fixed recording order
        # (seed 62026, independent of the training seed), so the 25% subset is inside 50%, which is inside 75%.
        vids = sorted({it["vid"] for it in train})
        random.Random(62026).shuffle(vids)
        keep = set(vids[:round(args.train_frac * len(vids))])
        train = [it for it in train if it["vid"] in keep]
        write(out / "train_subset.json", dict(frac=args.train_frac, recordings=sorted(keep), queries=len(train)))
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
            loss = loss_fn(model(segs, segmask, scal, src, cmask, text, tmask), iou, cmask, args.tau, args.pointwise)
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
    if args.final:
        test = load(args.feature, args.w, "test", args.sources, args.inputs)
        ts = predict(model, test, args, device)
        pred = out / "test_scores.json"
        write(pred, dict(qids=[it["qid"] for it in test], scores=ts))
        write(out / "test_seal.json", dict(utc=datetime.now(timezone.utc).isoformat(), sha256=digest(pred)))
        summary["test"], tper = evaluate(test, ts, with_map=True)
        (out / "test_per_query.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tper), encoding="utf8")
    write(out / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
