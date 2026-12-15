"""Query-conditioned residual before KAIST cross-attention.

The extra dataset column indexes a recording's seven M2D columns per window.
The output projection starts at zero. The branch has its own RNG stream.
"""
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

import controlled

FINE = Path(os.environ.get("DCASE_ROOT", "data")) / "assets/castella/fine160"


def cfg():
    return dict(hidden=128)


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
        self.h = c["hidden"]
        n = 7
        self.v = nn.Linear(768, self.h)
        self.pos = nn.Parameter(torch.randn(n, self.h) * .02)
        self.gate = nn.Sequential(nn.Linear(3 * 768, self.h), nn.GELU(), nn.Linear(self.h, 1))
        self.p = nn.Linear(self.h, 768)
        nn.init.zeros_(self.p.weight); nn.init.zeros_(self.p.bias)

    def columns(self, fine, valid):
        """fine [B, L, 7, 768] (L2-normalised), valid [B, L] -> tokens [B, L, n, 768], mask [B, L, n]."""
        tok, mask = fine, valid[..., None].expand(-1, -1, 7)
        return tok, mask

    def forward(self, fine, valid, window, text):
        tok, mask = self.columns(fine, valid)
        vals = self.v(tok) + self.pos
        n = tok.shape[2]
        ctx = torch.cat([tok, window[:, :, None].expand(-1, -1, n, -1), text[:, None, None].expand(-1, tok.shape[1], n, -1)], -1)
        w = torch.sigmoid(self.gate(ctx)).squeeze(-1) * mask
        pooled = (w[..., None] * vals).sum(2) / n
        return self.p(pooled) * valid[..., None]


class FineModel(nn.Module):
    def __init__(self, inner, c):
        super().__init__()
        self.inner, self.c = inner, c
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
