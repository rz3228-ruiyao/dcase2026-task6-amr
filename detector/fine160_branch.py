"""Route 1 (proposal modification 2) on the overlapping-window detector: 160 ms columns -> weighted branch -> added to the
input (pre-registered 12/10, shared notes "160 ms 输入同等条件重测"). Used only through train_f160.py / cache_f160.py.

Data path (patch_dataset): GridDataset.audio of exp G2R returns [768 window vector | recording index + 1 | 2 TEF] instead of
[768 | 2 TEF]; the 160 ms columns of every step's own 1 s window (assets/castella/fine160/{even,odd}, float16) are kept once
in RAM and looked up by that index inside the model, so the dataset cache does not grow 8-fold.
Model (make): FineModel wraps PhysicalDetector; before each forward it removes the index column and, unless kind == "strip",
adds P(sum_j w_j v_j / n) to the 768-d window vector of every valid step (P zero-initialised -> epoch 0 equals the base).
  kind "gate"  w_j = sigmoid(MLP([f_j; c; q]))  (proposal's per-column gate; c = the step's window vector, q = text row 0)
  kind "soft"  w_j = softmax_j((K f_j).(Q q)/sqrt(h)), Q zero-init (the 11/24 simplified branch)
  kind "strip" no branch (self-check: must reproduce the plain detector exactly)
  hidden h (gate MLP and value width), groups 7 or 3 (columns 0-1 / 2-4 / 5-6 averaged), ctx 0 or 1 (add the previous
  and next steps' windows: 21 columns)
Columns are L2-normalised like the window vectors. Branch parameters are created under a forked RNG seeded 62026, so
the detector's own random stream is the same as without the branch.
Config: environment variable FINE160 (JSON), written by the wrappers beside the run folder as <run>.fine160.json.
12/11 (user: "加跑非重叠窗"): exp G1 (non-overlapping 1 s grid, audio_1hz) is also accepted; there step t is the whole-second
window t, whose columns are fine160/even[t] (the even grid is exactly audio_1hz). The G2R path is unchanged.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_detector  # noqa: F401  (puts the KAIST upstream code on sys.path, as for train_v.py / cache_v.py)
import controlled

FINE = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6")) / "assets/castella/fine160"
GROUPS3 = ([0, 1], [2, 3, 4], [5, 6])


def cfg():
    c = json.loads(os.environ["FINE160"])
    assert c["kind"] in ("gate", "soft", "strip") and c.get("groups", 7) in (7, 3) and c.get("ctx", 0) in (0, 1), c
    return dict(kind=c["kind"], hidden=int(c.get("hidden", 128)), groups=int(c.get("groups", 7)), ctx=int(c.get("ctx", 0)))


class Store:
    """vid <-> index and the float16 columns, loaded lazily in the process that runs the model."""
    vids = sorted(p.stem for p in (FINE / "even").glob("*.npz"))
    index = {v: i for i, v in enumerate(vids)}
    data = None

    @classmethod
    def get(cls, i, length, device, rate=2):
        if cls.data is None:
            cls.data = {}
        if i not in cls.data:
            vid = cls.vids[i]
            with np.load(FINE / "even" / f"{vid}.npz") as f:
                even = torch.from_numpy(f["tokens"])
            with np.load(FINE / "odd" / f"{vid}.npz") as f:
                odd = torch.from_numpy(f["tokens"])
            cls.data[i] = (even, odd)
        even, odd = cls.data[i]
        if rate == 1:
            assert len(even) >= length, (cls.vids[i], length, len(even))
            return even[:length].to(device)
        t = (length + 1) // 2
        assert len(even) >= t and len(odd) >= t - 1, (cls.vids[i], length, len(even), len(odd))
        out = torch.empty(length, 7, 768, dtype=torch.float16)
        out[0::2], out[1::2] = even[:t], odd[:t - 1]
        return out.to(device)


def patch_dataset():
    original = controlled.GridDataset.audio
    if getattr(original, "fine160", False):
        return

    def audio(self, vid, duration):
        features, centers = original(self, vid, duration)
        assert self.exp in ("G2R", "G1") and features.shape[1] == 770, (self.exp, features.shape)
        idx = torch.full((len(features), 1), float(Store.index[vid] + 1))
        return torch.cat([features[:, :768], idx, features[:, 768:]], -1), centers
    audio.fine160 = True
    controlled.GridDataset.audio = audio


class Branch(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.kind, self.h, self.groups, self.ctx = c["kind"], c["hidden"], c["groups"], c["ctx"]
        n = self.groups * (3 if self.ctx else 1)
        self.v = nn.Linear(768, self.h)
        self.pos = nn.Parameter(torch.randn(n, self.h) * .02)
        if self.kind == "gate":
            self.gate = nn.Sequential(nn.Linear(3 * 768, self.h), nn.GELU(), nn.Linear(self.h, 1))
        else:
            self.k = nn.Linear(768, self.h)
            self.q = nn.Linear(768, self.h)
            nn.init.zeros_(self.q.weight); nn.init.zeros_(self.q.bias)
        self.p = nn.Linear(self.h, 768)
        nn.init.zeros_(self.p.weight); nn.init.zeros_(self.p.bias)

    def columns(self, fine, valid):
        """fine [B, L, 7, 768] (L2-normalised), valid [B, L] -> tokens [B, L, n, 768], mask [B, L, n]."""
        tok, mask = fine, valid[..., None].expand(-1, -1, 7)
        if self.groups == 3:
            tok = torch.stack([tok[:, :, g].mean(2) for g in GROUPS3], 2)
            mask = mask[..., :3]
        if self.ctx:
            pad_t, pad_m = torch.zeros_like(tok[:, :1]), torch.zeros_like(mask[:, :1])
            prev_t, prev_m = torch.cat([pad_t, tok[:, :-1]], 1), torch.cat([pad_m, mask[:, :-1]], 1)
            next_t, next_m = torch.cat([tok[:, 1:], pad_t], 1), torch.cat([mask[:, 1:], pad_m], 1)
            tok, mask = torch.cat([prev_t, tok, next_t], 2), torch.cat([prev_m, mask, next_m], 2)
        return tok, mask

    def forward(self, fine, valid, window, text):
        tok, mask = self.columns(fine, valid)
        vals = self.v(tok) + self.pos
        if self.kind == "gate":
            n = tok.shape[2]
            ctx = torch.cat([tok, window[:, :, None].expand(-1, -1, n, -1), text[:, None, None].expand(-1, tok.shape[1], n, -1)], -1)
            w = torch.sigmoid(self.gate(ctx)).squeeze(-1) * mask
            pooled = (w[..., None] * vals).sum(2) / n
        else:
            logits = (self.k(tok) * self.q(text)[:, None, None]).sum(-1) / math.sqrt(self.h)
            w = torch.nan_to_num(logits.masked_fill(~mask, float("-inf")).softmax(-1), nan=0.0)
            pooled = (w[..., None] * vals).sum(2)
        return self.p(pooled) * valid[..., None]


class FineModel(nn.Module):
    def __init__(self, inner, c):
        super().__init__()
        self.inner, self.c = inner, c
        if c["kind"] != "strip":
            # Initialize the CPU-only branch without reseeding the CUDA generator.
            cpu_before = torch.get_rng_state()
            device_before = torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(62026)
                self.branch = Branch(c)
            assert torch.equal(torch.get_rng_state(), cpu_before)
            if device_before is not None:
                assert torch.equal(torch.cuda.get_rng_state(), device_before)

    @property
    def native(self):
        return self.inner.native

    @property
    def rate(self):
        return self.inner.rate

    def forward(self, src_txt, src_txt_mask, src_aud, src_aud_mask, duration, targets=None):
        assert src_aud.shape[-1] == 771, src_aud.shape
        window, idx, tef = src_aud[..., :768], src_aud[..., 768], src_aud[..., 769:]
        if self.c["kind"] != "strip":
            valid = src_aud_mask.bool()
            lengths = valid.sum(1).tolist()
            fine = torch.zeros(*window.shape[:2], 7, 768, device=window.device)
            for b, n in enumerate(lengths):
                i = int(round(float(idx[b, 0]))) - 1
                fine[b, :n] = Store.get(i, n, window.device, self.rate).float()
            fine = fine / fine.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            window = window + self.branch(fine, valid, window, src_txt[:, 0])
        return self.inner(src_txt, src_txt_mask, torch.cat([window, tef], -1), src_aud_mask, duration, targets=targets)


def make(model, criterion, opt):
    return FineModel(model, cfg()), criterion
