"""Train a 1 Hz or true 2 Hz local head on the same frozen O23 candidate cache."""
import os
import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from metrics import by_qid
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runner"))
from detector_io import KAIST, digest, hits70, prediction, seed_all, write_json, write_lines
from qd_detr import CascadeRefinementDecoder
from span_utils import generalized_temporal_iou, span_cxw_to_xx, span_xx_to_cxw


class LocalHead(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.cascade = CascadeRefinementDecoder(256)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        prefix = "cascade_refine."
        self.cascade.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        self.proj = nn.Linear(768, 256, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, cache, anchors, mids, duration, rate, radius=10):
        cw, h = cache["cw"], cache["h"]
        mem = cache["memory"][cache["valid"].bool()][:len(anchors)]
        if len(mem) != len(anchors) or not len(mem):
            raise ValueError("F1 has insufficient valid memory")
        if rate == 2:
            z = anchors.new_empty((len(anchors)*2-1, 768))
            z[::2], z[1::2] = anchors, mids
            dense = mem.new_empty((len(z), mem.shape[-1]))
            dense[::2], dense[1::2] = mem, (mem[1:]+mem[:-1])*.5
            mem = dense
        else:
            z = anchors
        context = mem + self.proj(F.normalize(z, dim=-1))
        centers = torch.arange(len(z), device=z.device, dtype=z.dtype) / rate + .5
        endpoints = span_cxw_to_xx(cw) * duration
        margin = (0.5*cw[:, 1]*duration).clamp(5,20) if radius=="adaptive" else radius
        lower = (endpoints[:, 0]-margin).clamp(0, duration)
        upper = (endpoints[:, 1]+margin).clamp(0, duration)
        left, right = (torch.searchsorted(centers, edge.contiguous()) for edge in (lower, upper))
        empty = right <= left
        nearest = (centers[None, :] - cw[:, :1]*duration).abs().argmin(1)
        left = torch.where(empty, nearest, left)
        count = torch.where(empty, 1, right-left)
        offset = torch.arange(int(count.max()), device=z.device)
        indices = (left[:, None]+offset).clamp(max=len(z)-1)
        table = self.cascade.rel_pos_emb.weight
        sec = (offset / rate).clamp(max=len(table)-1)
        idx = sec.long()
        position = torch.lerp(table[idx], table[(idx+1).clamp(max=len(table)-1)], (sec-idx)[:,None])
        values = context[indices] + position[None]
        q = h[:,None]
        for layer in self.cascade.layers:
            q = layer(q, values, offset[None] >= count[:,None])
        updated = cw + self.cascade.delta_scale * self.cascade.delta_head(q[:,0]).tanh()
        return torch.stack((updated[:,0].clamp(0,1), updated[:,1].clamp(.001,1)), dim=1), int(empty.sum())


def match(cache, truth, seed, epoch):
    gt = truth["relevant_windows"]
    rng = random.Random(f"{seed}/{epoch}/{truth['qid']}")
    take = sorted(rng.sample(range(len(gt)), min(5, len(gt))))
    xx = torch.tensor([gt[i] for i in take], dtype=torch.float32, device=cache["cw"].device) / truth["duration"]
    target = span_xx_to_cxw(xx)
    first = cache["cw"]
    cost = 10*torch.cdist(first, target, p=1) - generalized_temporal_iou(span_cxw_to_xx(first), xx) - 4*cache["scores"][:,None]
    slots, ids = linear_sum_assignment(cost.cpu().numpy())
    return slots, target[ids], [take[i] for i in ids]


def batch_loss(output, target):
    return 10*F.l1_loss(output, target) + 1-generalized_temporal_iou(span_cxw_to_xx(output), span_cxw_to_xx(target)).diag().mean()


class Split:
    def __init__(self, split, run, gt, opt, ck_hash):
        self.run, self.opt, self.gt = run, opt, by_qid(gt)
        self.index = by_qid(run/"index.jsonl")
        mf = json.loads((run/"manifest.json").read_text())
        if mf["split"] != split or mf["checkpoint_sha256"] != ck_hash or mf["cache_sha256"] != digest(run/"index.jsonl"):
            raise ValueError(f"Unexpected {split} F1 provenance")
        if set(self.index)-set(self.gt):
            raise ValueError(f"{split} F1 label IDs disagree")
        self.lengths, issues = {}, {}
        for qid, idx in self.index.items():
            row, vid = self.gt[qid], idx["vid"]
            if any(row[k] != idx[k] for k in ("vid","query","duration")) or digest(run/idx["file"]) != idx["sha256"]:
                raise ValueError(f"F1 index mismatch {qid}")
            if vid in self.lengths or vid in issues:
                continue
            try:
                recs = []
                for group in ("audio_1hz","audio_2hz_odd"):
                    rec = json.loads((opt.receipts/group/(vid+".json")).read_text())
                    if rec["sha256"] != digest(opt.features/group/(vid+".npz")):
                        raise ValueError(f"{group} checksum")
                    recs.append(rec)
                a, b = (r["source"] for r in recs)
                t = min(a["N"], int(row["duration"]*16000)) // 16000
                audited = True
                if abs(a["N"]/16000-row["duration"]) >= 1:
                    audit = json.loads((opt.receipts/"timeline"/(vid+".json")).read_text())
                    audited = (audit.get("accepted") and audit["raw_sha256"] == a["raw_sha256"]
                               and audit["anchor_sha256"] == recs[0]["sha256"])
                if (a["N"] < 16000 or not audited or
                    a["D"] != row["duration"] or a["raw_sha256"] != b["raw_sha256"] or
                    recs[0]["recipe"]["weights"] != recs[1]["recipe"]["weights"] or
                    a["T"] != t or b["T"] != t or t < 1 or recs[0]["shape"][0] < t or
                    recs[1]["shape"] != [t-1,768] or
                    a["centers"][:t] != [8000+16000*j for j in range(t)] or
                    b["centers"] != [16000*j for j in range(1,t)]):
                    raise ValueError("Inconsistent physical grids")
                self.lengths[vid] = t
            except (OSError, ValueError, KeyError) as exc:
                issues[vid] = str(exc)
        frozen = getattr(opt, split+"_qids", None)
        allowed = set(frozen.read_text(encoding="utf-8-sig").splitlines()) if frozen else set(self.gt)
        self.ids = [q for q in self.gt if q in allowed and q in self.index and self.gt[q]["vid"] in self.lengths]
        if frozen and len(self.ids) != len(allowed):
            raise ValueError(f"{split}: frozen queries unavailable ({len(self.ids)}/{len(allowed)}): {list(issues.items())[:2]}")
        self.cached = {}
        selected = set(self.ids)
        self.coverage = dict(f1_sha256=mf["cache_sha256"], label_sha256=digest(gt), f1_audio=mf["audio_dir"],
                             population=len(self.gt), ready=len(self.ids), issues=issues,
                             missing_qids=[q for q in self.gt if q not in selected])
        if not self.ids or len(self.ids) < len(self.gt) and not opt.allow_partial:
            raise ValueError(f"{split} coverage {len(self.ids)}/{len(self.gt)}. Examples: {list(issues.items())[:3]}")

    def load(self, q):
        if q in self.cached:
            return self.cached[q]
        idx = self.index[q]
        vid = idx["vid"]
        with np.load(self.run/idx["file"]) as z:
            cache = {k:torch.from_numpy(z[k]).to(self.opt.device) for k in ("h","cw","memory","valid","scores","rank")}
        features = []
        for group in ("audio_1hz","audio_2hz_odd"):
            with np.load(self.opt.features/group/(vid+".npz")) as z:
                features.append(torch.from_numpy(z["features"][:self.lengths[vid]]).to(self.opt.device))
        item = cache, features, self.gt[q]
        if len(self.cached) < 400:
            self.cached[q] = item
        return item


@torch.no_grad()
def validate(head, split, rate):
    head.eval()
    rows, continuous, hits, fallbacks = [], [], 0, 0
    for q in split.ids:
        f1, features, truth = split.load(q)
        output, fallback = head(f1, *features, truth["duration"], rate)
        row, raw = prediction(truth, output, f1["scores"], f1["rank"].cpu(), truth["duration"])
        rows.append(row)
        continuous.append(dict(qid=q, vid=truth["vid"], duration=truth["duration"], windows=raw))
        hits += hits70(row, truth)[0]
        fallbacks += fallback
    return rows, continuous, hits, fallbacks


def fit(args, work):
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    chk = digest(args.checkpoint)
    train = Split("train", args.train_f1, args.train_gt, args, chk)
    val = Split("val", args.val_f1, args.val_gt, args, chk)
    if set(r["vid"] for r in train.gt.values()) & set(r["vid"] for r in val.gt.values()):
        raise ValueError("Training and validation recordings overlap")
    head = LocalHead(args.checkpoint).to(args.device)
    params = sum(p.numel() for p in head.parameters())
    if params != 826626:
        raise ValueError(f"Unexpected parameter count {params}")
    optimizer = torch.optim.AdamW(head.parameters(), lr=8e-5, weight_decay=1e-4)
    report = dict(rate=args.rate, seed=args.seed, device=args.device, train=train.coverage, val=val.coverage,
                  checkpoint=chk, parameters=params, epochs=[], zero_step_hits=validate(head, val, args.rate)[2])
    best = -1
    for epoch in range(1,args.epochs+1):
        order = train.ids.copy()
        random.Random(f"{args.seed}/{epoch}/order").shuffle(order)
        head.train()
        matching = []
        for start in range(0,len(order),args.batch):
            batch = order[start:start+args.batch]
            total_matches = sum(min(5,len(train.gt[q]["relevant_windows"])) for q in batch)
            optimizer.zero_grad()
            for q in batch:
                f1, features, truth = train.load(q)
                slots, target, gt_indices = match(f1, truth, args.seed, epoch)
                matching.append(dict(qid=q, slot_id=slots.tolist(), gt_index=gt_indices))
                output, _ = head(f1, *features, truth["duration"], args.rate)
                loss = batch_loss(output[slots],target) * (len(slots)/total_matches)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite loss for {q}")
                loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), .1, error_if_nonfinite=True)
            optimizer.step()
        rows, raw, hits, fallbacks = validate(head, val, args.rate)
        match_file = work/f"matches_{epoch:02}.jsonl"
        write_lines(match_file, matching)
        report["epochs"].append(dict(epoch=epoch, val_hits=hits, val_qids=len(rows),
                                     fallback_crops=fallbacks, matches_sha256=digest(match_file)))
        if hits > best:
            best = hits
            report["best_epoch"] = epoch
            torch.save(head.state_dict(), work/"best.pth")
            write_lines(work/"val_preds.jsonl", rows)
            write_lines(work/"val_continuous.jsonl", raw)
        print(f"epoch {epoch}: {hits}/{len(rows)}", flush=True)
    write_json(work/"manifest.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train-f1","val-f1","out"):
        p.add_argument("--"+name, required=True, type=Path)
    base = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
    for split in ("train","val"):
        p.add_argument("--"+split+"-gt",type=Path, default=base/f"manifests/official_35fcbaf/castella_{split}_release.jsonl")
        p.add_argument("--"+split+"-qids",type=Path,help="Frozen exact population, one qid per line")
    p.add_argument("--features",type=Path,default=base/"assets/castella/m2d2025_f32_v1")
    p.add_argument("--receipts",type=Path,default=base/"manifests/m2d2025_f32_v1/castella")
    p.add_argument("--checkpoint",type=Path,default=KAIST/"checkpoints/system3_seed2023.pth")
    p.add_argument("--rate",type=int,choices=(1,2),required=True)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--seed",type=int,default=2023)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--allow-partial",action="store_true")
    args = p.parse_args()
    if min(args.batch,args.epochs,args.threads) <= 0 or args.out.exists():
        p.error("Positive batch/epochs/threads and a fresh output directory are required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=args.out.name+"_") as temp:
        work = Path(temp)/"payload"
        work.mkdir()
        fit(args, work)
        work.rename(args.out)
