"""B4 / B4c: local refinement head on A2's frozen orange candidates, with or without text-weighted fine tokens.

Frozen detector: A2 = single_session/formal2023_W2, best.pth (earliest best orange, e166, 117/338).
Inputs come from RUN/a3/cache/A2_{train,val}.pt (slot state h, coarse spans, scores, memory per second).

Head (both arms) = evaluation/train_local.LocalHead initialised from A2's own cascade_refine weights:
real-seconds +/-10 s crop, positions from the cascade's rel_pos_emb, memory + zero-init proj(own 2 s input vector),
re-matched Hungarian (train_local.match), loss 10*L1 + (1 - gIoU).
B4 adds, per memory second k, a readout of the 160 ms fine tokens of seconds k-1..k+1 (full resolution):
  alpha_j = softmax_j((Wq t)·(Wk f_j) / 16)            t = mean of the query's text vectors, Wq zero-init (uniform start)
  r_k     = sum_j alpha_j (Wv f_j + pos(tau_j - (k+.5) + 1.5 s))   pos = rel_pos_emb interpolated in seconds
  memory_k += P(r_k)                                     P zero-init, so B4 starts exactly at B4c
Fixed: seed 2023, 200 epochs, batch 32, AdamW lr 8e-5 wd 1e-4, clip 0.1, FP32. Earliest best val orange R1@0.7.
Usage: b4_local.py B4c | B4 FINE_DIR
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from common import RUN, OLD, FEAT, LABELS, TASK, cohort, read, save
sys.path.insert(0, str(TASK / "evaluation"))
from train_local import LocalHead, batch_loss, match
from detector_io import digest, hits70, prediction, seed_all, write_json, write_lines
from train_detector import save_atomic
from span_utils import span_cxw_to_xx

A2 = OLD / "formal2023_W2"
SEED, EPOCHS, BATCH, LR = 2023, 200, 32, 8e-5
DEV = "cuda"


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x.strip()]


class FineBranch(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.q = nn.Linear(768, 256, bias=False)
        nn.init.zeros_(self.q.weight)
        self.k = nn.Linear(768, 256, bias=False)
        self.v = nn.Linear(768, 256, bias=False)
        self.out = nn.Linear(256, 256, bias=False)
        nn.init.zeros_(self.out.weight)
        self.table = table  # the head's rel_pos_emb weight (shared, so positions are in the cascade's units)

    def forward(self, fine, rel, mask, text):
        """fine [B,T,J,768], rel [B,T,J] seconds from the memory centre, mask [B,T,J], text [B,768] -> [B,T,256]."""
        keys = self.k(fine)
        logits = (keys * self.q(text)[:, None, None]).sum(-1) / 16
        alpha = logits.masked_fill(~mask, float("-inf")).softmax(-1).nan_to_num(0.)
        sec = (rel + 1.5).clamp(0, len(self.table) - 1)
        lo = sec.floor().long()
        pos = torch.lerp(self.table[lo], self.table[(lo + 1).clamp_max(len(self.table) - 1)], (sec - lo)[..., None])
        values = self.v(fine) + pos
        return self.out((alpha[..., None] * values).sum(-2))


class Head(nn.Module):
    def __init__(self, fine):
        super().__init__()
        self.local = LocalHead(A2 / "best.pth")
        self.fine = FineBranch(self.local.cascade.rel_pos_emb.weight) if fine else None


class Data:
    def __init__(self, split, fine_dir=None):
        self.split = split
        items = torch.load(RUN / "a3/cache" / f"A2_{split}.pt", weights_only=False)
        self.ids = cohort(split)
        assert [r["qid"] for r in items] == self.ids
        truth = {r["qid"]: r for r in lines(LABELS / f"castella_{split}_release.jsonl")}
        self.truth = [truth[q] for q in self.ids]
        self.cpu_cache = [dict(cw=r["coarse"], scores=r["scores"]) for r in items]
        audio_dir = Path(read(A2 / "config.json")["audio_dir"]).parent / "audio_2s_1hz"
        mem, aud, text = [], [], []
        self.fine_raw, self.fine_of = [], []   # per recording (tokens [T,7,768], offsets [T,7], mask [T,7]); per query index
        seen = {}
        for r, t in zip(items, self.truth):
            n = len(r["memory"])
            assert torch.allclose(r["centers"], torch.arange(n, dtype=torch.float32) + .5)
            mem.append(r["memory"])
            a = torch.from_numpy(np.load(audio_dir / (r["vid"] + ".npz"))["features"][:n])
            aud.append(F.normalize(a, dim=-1))
            x = np.load(FEAT / "text" / ("qid" + r["qid"] + ".npz"))["last_hidden_state"]
            text.append(F.normalize(torch.from_numpy(x.mean(0)), dim=-1))
            if fine_dir:
                if r["vid"] not in seen:
                    z = np.load(Path(fine_dir) / (r["vid"] + ".npz"))
                    seen[r["vid"]] = len(self.fine_raw)
                    self.fine_raw.append(tuple(torch.from_numpy(z[k][:n]) for k in ("tokens", "offsets", "mask")))
                    assert len(self.fine_raw[-1][0]) == n, r["vid"]
                self.fine_of.append(seen[r["vid"]])
        self.data = dict(h=torch.stack([r["h"] for r in items]).cuda(), cw=torch.stack([r["coarse"] for r in items]).cuda(),
                         scores=torch.stack([r["scores"] for r in items]).cuda(),
                         rank=torch.stack([r["scores"].argsort(descending=True, stable=True) for r in items]).cuda(),
                         memory=pad_sequence(mem, batch_first=True).cuda(), audio=pad_sequence(aud, batch_first=True).cuda(),
                         length=torch.tensor([len(m) for m in mem]).cuda(), text=torch.stack(text).cuda(),
                         duration=torch.tensor([t["duration"] for t in self.truth], dtype=torch.float32).cuda())
        self.fine = bool(fine_dir)
        self.static = {}

    def neighbourhood(self, indices, length):
        """Fine tokens of seconds k-1, k, k+1 for every memory second k: tokens [B,L,21,768], rel [B,L,21] s, mask."""
        toks, offs, oks = zip(*(self.fine_raw[self.fine_of[i]] for i in indices))
        tok = pad_sequence(toks, batch_first=True).to(DEV, non_blocking=True)[:, :length]
        off = pad_sequence(offs, batch_first=True).to(DEV, non_blocking=True)[:, :length]
        ok = pad_sequence(oks, batch_first=True).to(DEV, non_blocking=True)[:, :length].float()
        def shifted(x, value):
            p = F.pad(x.movedim(1, -1), (1, 1), value=value).movedim(-1, 1)  # pad the time axis by one on each side
            return torch.stack([p[:, j:j + x.shape[1]] for j in range(3)], 2)  # [B,L,3,...]
        shift = torch.tensor([-1., 0., 1.], device=tok.device)[None, None, :, None]
        rel = (shifted(off, 0.) + shift - .5).flatten(2, 3)
        return shifted(tok, 0.).flatten(2, 3), rel, shifted(ok, 0.).flatten(2, 3)

    def matches(self, epoch):
        out = []
        for i, t in enumerate(self.truth):
            if i not in self.static:
                slots, target, gt = match(self.cpu_cache[i], t, SEED, epoch)
                row = (slots.tolist(), target, gt)
                if len(t["relevant_windows"]) <= 5:
                    self.static[i] = row
            else:
                row = self.static[i]
            out.append(row)
        return out

    def jittered(self, epoch, a, b, p=.5):
        """B5: fresh deterministic jitter of the coarse candidates for one epoch, plus Hungarian matches on them.

        Each candidate is jittered with probability p: start and end get independent N(0, sigma) noise (s),
        sigma = a * candidate length + b; clipped to the recording with a minimum width of 1 s. h is unchanged.
        """
        out_cw, out_match = [], []
        for i, t in enumerate(self.truth):
            rng = np.random.default_rng(np.frombuffer(f"{SEED}/{epoch}/{t['qid']}".encode(), np.uint8).astype(np.uint32))
            d = t["duration"]
            cw = self.cpu_cache[i]["cw"].double()
            xy = span_cxw_to_xx(cw) * d
            sigma = a * (xy[:, 1] - xy[:, 0]) + b
            noise = torch.from_numpy(rng.normal(0, 1, (len(cw), 2))) * sigma[:, None]
            on = torch.from_numpy(rng.random(len(cw)) < p)
            xy = torch.where(on[:, None], xy + noise, xy).clamp(0, d)
            xy = torch.stack((xy.min(1).values, xy.max(1).values), 1)
            short = (xy[:, 1] - xy[:, 0]) < 1
            mid = ((xy[:, 0] + xy[:, 1]) / 2).clamp(.5, d - .5)
            xy = torch.where(short[:, None], torch.stack((mid - .5, mid + .5), 1), xy)
            new = torch.stack(((xy[:, 0] + xy[:, 1]) / 2 / d, (xy[:, 1] - xy[:, 0]) / d), 1).float()
            new = torch.where(on[:, None], new, self.cpu_cache[i]["cw"])
            slots, target, gt = match(dict(cw=new, scores=self.cpu_cache[i]["scores"]), t, SEED, epoch)
            out_cw.append(new)
            out_match.append((slots.tolist(), target, gt))
        return torch.stack(out_cw).cuda(), out_match

    def forward(self, head, indices, cw_override=None):
        d, rate = self.data, 1
        ix = torch.as_tensor(indices, device="cuda")
        cw = d["cw"][ix] if cw_override is None else cw_override[ix]
        h, duration, n = d["h"][ix], d["duration"][ix, None], d["length"][ix, None]
        memory = d["memory"][ix] + head.local.proj(d["audio"][ix])
        if head.fine is not None:
            fine, rel, mask = self.neighbourhood(indices, memory.shape[1])
            pad = memory.shape[1] - fine.shape[1]
            if pad:
                fine, rel, mask = F.pad(fine, (0, 0, 0, 0, 0, pad)), F.pad(rel, (0, 0, 0, pad)), F.pad(mask, (0, 0, 0, pad))
            memory = memory + head.fine(fine, rel, mask > .5, d["text"][ix])
        bounds = span_cxw_to_xx(cw) * duration[..., None]
        def locate(edge):
            return ((edge.clamp_min(0).minimum(duration) - .5) * rate).ceil().long().clamp_min(0).minimum(n)
        lo, hi = locate(bounds[..., 0] - 10), locate(bounds[..., 1] + 10)
        empty = hi <= lo
        nearest = ((cw[..., 0] * duration - .5) * rate - .5).ceil().long().clamp_min(0).minimum(n - 1)
        lo = torch.where(empty, nearest, lo)
        count = torch.where(empty, 1, hi - lo)
        offsets = torch.arange(int(count.max()), device="cuda")
        ix_time = (lo[..., None] + offsets).clamp_max(memory.size(1) - 1)
        context = memory[torch.arange(len(ix), device="cuda")[:, None, None], ix_time]
        table = head.local.cascade.rel_pos_emb.weight
        sec = (offsets / rate).clamp_max(len(table) - 1)
        pos = torch.lerp(table[sec.long()], table[(sec.long() + 1).clamp_max(len(table) - 1)], (sec - sec.long())[:, None])
        v = (context + pos).flatten(0, 1)
        q = h.flatten(0, 1)[:, None]
        mask = (offsets >= count[..., None]).flatten(0, 1)
        for layer in head.local.cascade.layers:
            q = layer(q, v, mask)
        c = head.local.cascade
        updated = cw + c.delta_scale * c.delta_head(q[:, 0]).tanh().reshape_as(cw)
        return torch.stack((updated[..., 0].clamp(0, 1), updated[..., 1].clamp(.001, 1)), dim=-1)


@torch.no_grad()
def validate(head, val):
    head.eval()
    preds, raw, r1, top10 = [], [], 0, 0
    for i in range(0, len(val.ids), BATCH):
        ids = list(range(i, min(i + BATCH, len(val.ids))))
        out = val.forward(head, ids).cpu()
        for j, k in enumerate(ids):
            t = val.truth[k]
            p, v = prediction(t, out[j], val.data["scores"][k].cpu(), val.data["rank"][k].cpu(), t["duration"])
            a, b = hits70(p, t)
            r1, top10 = r1 + a, top10 + b
            preds.append(p)
            raw.append(dict(qid=t["qid"], vid=t["vid"], duration=t["duration"], rank_to_slot=val.data["rank"][k].tolist(),
                            pred_relevant_windows=v))
    return preds, raw, r1, top10


def main(arm, fine_dir=None):
    assert arm in ("B4c", "B4", "B5c", "B5") and (arm in ("B4", "B5")) == bool(fine_dir)
    jitter = arm in ("B5c", "B5")
    cal = read(RUN / "b5/calibration.json") if jitter else None
    seed_all(SEED)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = RUN / arm
    out.mkdir(parents=True, exist_ok=True)
    train, val = Data("train", fine_dir), Data("val", fine_dir)
    head = Head(bool(fine_dir)).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
    cfg = dict(arm=arm, frozen=str(A2 / "best.pth"), frozen_sha=digest(A2 / "best.pth"), seed=SEED, epochs=EPOCHS,
               batch=BATCH, lr=LR, wd=1e-4, clip=.1, precision="FP32", fine=str(fine_dir) if fine_dir else None,
               cache_seal=digest(RUN / "a3/cache/A2_seal.json"), code_sha=digest(__file__),
               params=sum(p.numel() for p in head.parameters()))
    if jitter:
        cfg.update(jitter=dict(a=cal["a"], b=cal["b"], p=.5, min_width_s=1.0, seed="seed/epoch/qid", validation="none",
                               calibration_sha=digest(RUN / "b5/calibration.json")))
    if (out / "config.json").exists() and read(out / "config.json") != cfg:
        raise ValueError("B4 inputs or configuration changed")
    write_json(out / "config.json", cfg)
    preds, raw, r1, top10 = validate(head, val)
    write_json(out / "initial.json", dict(r1_hits=r1, top10_hits=top10, note="epoch 0 = A2's own cascade on its own candidates",
                                          a2_selected=dict(r1_hits=117, top10_hits=187)))
    print("initial", r1, top10, flush=True)
    if arm != "B4c":
        # Zero-init branches and train-only jitter must leave epoch 0 byte-identical to the control.
        control = [json.loads(x) for x in (RUN / "B4c/epoch0_val_preds.jsonl").read_text(encoding="utf8").splitlines()]
        assert [p["pred_relevant_windows"] for p in preds] == [p["pred_relevant_windows"] for p in control]
    else:
        write_lines(out / "epoch0_val_preds.jsonl", preds)
    start, best, best_epoch = 0, -1, 0
    if (out / "last.pth").is_file():
        ck = torch.load(out / "last.pth", map_location="cpu", weights_only=True)
        head.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["rng"])
        start, best, best_epoch = ck["epoch"], ck["best"], ck["best_epoch"]
    from common import STOP
    for e in range(start + 1, EPOCHS + 1):
        t0 = time.monotonic()
        cw_e = None
        if jitter:
            cw_e, matches = train.jittered(e, cal["a"], cal["b"])
        else:
            matches = train.matches(e)
        order = list(range(len(train.ids)))
        random.Random(f"{SEED}/{e}/order").shuffle(order)
        head.train()
        for i in range(0, len(order), BATCH):
            ids = order[i:i + BATCH]
            output = train.forward(head, ids, cw_e)
            predicted = torch.cat([output[j, matches[k][0]] for j, k in enumerate(ids)])
            target = torch.cat([matches[k][1] for k in ids]).cuda()
            loss = batch_loss(predicted, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), .1, error_if_nonfinite=True)
            opt.step()
        preds, raw, r1, top10 = validate(head, val)
        folder = out / f"epoch_{e:03d}"
        folder.mkdir(exist_ok=True)
        write_lines(folder / "val_preds.jsonl", preds)
        write_lines(folder / "continuous.jsonl", raw)
        m = dict(epoch=e, n=len(preds), r1_hits=r1, oracle10_hits=top10, R1_at_07=100 * r1 / len(preds),
                 seconds=time.monotonic() - t0)
        write_json(folder / "metrics.json", m)
        if r1 > best:
            best, best_epoch = r1, e
            save_atomic(out, "best.pth", dict(epoch=e, model=head.state_dict(), hits=best))
        save_atomic(out, "last.pth", dict(epoch=e, model=head.state_dict(), optimizer=opt.state_dict(),
                                          rng=torch.cuda.get_rng_state(), best=best, best_epoch=best_epoch))
        write_json(out / "progress.json", dict(completed_epochs=e))
        print(json.dumps(m), flush=True)
        if STOP.exists():
            return


if __name__ == "__main__":
    main(*sys.argv[1:])
