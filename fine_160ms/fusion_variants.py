"""Zero-initialised input-side variants for the quick screen. Every arm starts exactly at its base arm.

The dataset appends an extra stream E between the 768-d audio vector and the two TEF columns:
src_aud = [v(768), extra(E), tef(2)]. The wrapper fuses v with the extra stream and hands the base model
[v'(768), tef(2)], so the native detector, losses and observers are unchanged.

  a4  (exp G2R): extra = 2 s window vector centred at the same 0.5 s step (audio_2s_1hz at k+.5, wide_odd at k+1).
                 v' = v + g * P(norm(extra)),  g = sigmoid(w.[v; mean text] + b),  P zero-init.
  b1/b2/b3, c2 : added once their features exist (see prepare()).
Call prepare(name) before the trainer builds its datasets (train_arm.py does this).
"""
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import detector_io  # noqa: F401  (puts the KAIST sources on sys.path first)
import controlled

RUN = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/quick_screen")
EXTRA_DIM = {"a4": 768, "c2_msclap": 1024, "c2_passt": 768}
_ACTIVE = {}


def _norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _a4_extra(directory, vid, n_steps):
    wide = np.load(directory.parent / "audio_2s_1hz" / (vid + ".npz"))["features"]
    odd = np.load(RUN / "features/audio_2s_2hz_odd" / (vid + ".npz"))["features"]
    t = (n_steps + 1) // 2
    out = np.empty((n_steps, 768), np.float32)
    out[::2] = wide[:t]
    out[1::2] = odd[:t - 1]
    assert wide.shape[0] >= t and odd.shape[0] == t - 1, vid
    return _norm(out)


def prepare(name):
    """Patch GridDataset.audio so every item carries the arm's extra stream."""
    if name in _ACTIVE:
        return
    original = controlled.GridDataset.audio

    def audio(self, vid, duration):
        features, centers = original(self, vid, duration)
        directory = Path(self.native.a_feat_dir)
        if name == "a4":
            assert self.exp == "G2R"
            extra = _a4_extra(directory, vid, len(features))
        elif name.startswith("c2_"):
            # C2: another encoder's 1 s window / 1 s hop vector for the same second (same grid as audio_1hz).
            assert self.exp == "G1"
            enc = np.load(RUN / "features/d3" / name[3:] / (vid + ".npz"))["features"][:len(features)]
            assert len(enc) == len(features), (name, vid, enc.shape, features.shape)
            extra = _norm(enc.astype(np.float32))
        else:
            raise ValueError(name)
        extra = torch.from_numpy(extra)
        return torch.cat((features[:, :768], extra, features[:, 768:]), -1), centers

    controlled.GridDataset.audio = audio
    _ACTIVE[name] = True


class Fused(nn.Module):
    def __init__(self, base, name):
        super().__init__()
        self.base, self.name = base, name
        self.native, self.rate = base.native, base.rate
        e = EXTRA_DIM[name]
        self.proj = nn.Linear(e, 768, bias=False)
        nn.init.zeros_(self.proj.weight)
        self.gate = None
        if name == "a4":
            self.gate = nn.Linear(768 * 2, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, src_txt, src_txt_mask, src_aud, src_aud_mask, duration, targets=None):
        e = EXTRA_DIM[self.name]
        v, extra, tef = src_aud[..., :768], src_aud[..., 768:768 + e], src_aud[..., -2:]
        if self.gate is None:  # C2: plain zero-init projection added to the M2D audio input; text stays M2D
            fused = v + self.proj(extra)
        else:
            mask = src_txt_mask[..., None].to(src_txt.dtype)
            text = (src_txt * mask).sum(1) / mask.sum(1).clamp_min(1)
            g = torch.sigmoid(self.gate(torch.cat((v, text[:, None].expand(-1, v.shape[1], -1)), -1)))
            fused = v + g * self.proj(extra)
        return self.base(src_txt, src_txt_mask, torch.cat((fused, tef), -1), src_aud_mask, duration, targets)


def a4(model, criterion, opt):
    prepare("a4")
    return Fused(model, "a4"), criterion


def c2_msclap(model, criterion, opt):
    prepare("c2_msclap")
    return Fused(model, "c2_msclap"), criterion


def c2_passt(model, criterion, opt):
    prepare("c2_passt")
    return Fused(model, "c2_passt"), criterion
