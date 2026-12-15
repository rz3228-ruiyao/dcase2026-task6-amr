"""Pure-160ms Minimal Dual-Scale Boundary Contrast Refiner (577,285 trainable params).

Architecture:
  1. Single-scale 160 ms fine encoder: L2-norm + InputDropout(0.35) + Conv1d(k=3, d=128) + T2A Cross-Attention + FFN.
  2. Minimal translation-invariant candidate query: side_emb(start/end) + source_emb(decoder/saliency) + log_width.
     The projected query and fine audio are independent of the reranking memory.
  3. Dual-scale local boundary contrast over 5 discrete integer-second shifts Delta in {-2, -1, 0(KEEP), +1, +2}:
     - Narrow window (+/-0.5 s): sharp transient onset/offset contrast [v_left, v_right, inside - outside]
     - Wide window   (+/-1.2 s): sustained event-vs-background contrast [v_left, v_right, inside - outside]
  4. Each shift logit is a scaled query-key dot product plus a learned shift bias.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

SHIFTS = (-2.0, -1.0, 0.0, 1.0, 2.0)
KEEP_IDX = 2


class MinimalDualScaleRefiner(nn.Module):
    """Pure 160 ms boundary refiner with dual-scale (+/-0.5s & +/-1.2s) boundary contrast pooling."""

    def __init__(
        self,
        fine_dim=768,
        txt_dim=256,
        d=128,
        nhead=4,
        input_dropout=0.35,
        dropout=0.2,
        w_narrow=0.5,
        w_wide=1.2,
    ):
        super().__init__()
        self.d = d
        self.w_narrow = w_narrow
        self.w_wide = w_wide
        self.register_buffer("shifts", torch.tensor(SHIFTS, dtype=torch.float32))

        # 1. Plain single-scale 160 ms encoder (Conv k=3 + T2A Cross-Attention + FFN)
        self.in_drop = nn.Dropout(input_dropout)
        self.temporal_conv = nn.Conv1d(fine_dim, d, kernel_size=3, stride=1, padding=1)
        self.conv_norm = nn.LayerNorm(d)
        self.conv_drop = nn.Dropout(dropout)

        self.txt_proj = nn.Sequential(nn.Linear(txt_dim, d), nn.LayerNorm(d))
        self.cross_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(d)
        self.attn_drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
        )
        self.ffn_norm = nn.LayerNorm(d)
        self.ffn_drop = nn.Dropout(dropout)

        # 2. Minimal candidate query (ONLY side + source + log_width)
        self.side_emb = nn.Embedding(2, d)
        self.src_emb = nn.Embedding(2, d)
        self.width_proj = nn.Linear(1, d)
        self.query_norm = nn.LayerNorm(d)

        # 3. Dual-scale (+/-0.5s & +/-1.2s) local boundary contrast scorer over 5 integer shifts
        self.empty_side = nn.Parameter(torch.zeros(d))
        self.boundary_proj = nn.Sequential(
            nn.Linear(6 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        self.shift_bias = nn.Parameter(torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32))

    def encode_fine(self, fine_audio, fine_pad, text_256, text_pad):
        x = F.normalize(fine_audio, p=2, dim=-1, eps=1e-6)
        x = x.masked_fill(fine_pad.unsqueeze(-1), 0.0)
        x = self.in_drop(x)

        h = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        h = self.conv_drop(self.conv_norm(F.gelu(h)))
        h = h.masked_fill(fine_pad.unsqueeze(-1), 0.0)

        t = self.txt_proj(text_256)
        attn_out, _ = self.cross_attn(query=h, key=t, value=t, key_padding_mask=text_pad, need_weights=False)
        h = self.attn_norm(h + self.attn_drop(attn_out))
        h = self.ffn_norm(h + self.ffn_drop(self.ffn(h)))
        h = h.masked_fill(fine_pad.unsqueeze(-1), 0.0)
        return h

    def _pool_lr_contrast(self, h, ft, vtok, t_flat, w, B, N, S, sign):
        m_left = (ft >= t_flat - w) & (ft < t_flat) & vtok
        m_right = (ft >= t_flat) & (ft < t_flat + w) & vtok
        cnt_l = m_left.sum(dim=-1)
        cnt_r = m_right.sum(dim=-1)
        wl = m_left.to(h.dtype) / cnt_l.clamp_min(1).unsqueeze(-1).to(h.dtype)
        wr = m_right.to(h.dtype) / cnt_r.clamp_min(1).unsqueeze(-1).to(h.dtype)
        v_left = torch.bmm(wl, h)
        v_right = torch.bmm(wr, h)
        v_left = torch.where((cnt_l > 0).unsqueeze(-1), v_left, self.empty_side.expand_as(v_left))
        v_right = torch.where((cnt_r > 0).unsqueeze(-1), v_right, self.empty_side.expand_as(v_right))
        v_left = v_left.reshape(B, N, 2, S, self.d)
        v_right = v_right.reshape(B, N, 2, S, self.d)
        v_trans = (v_right - v_left) * sign
        return v_left, v_right, v_trans

    def forward(self, source, boxes_s, durations, text_256, text_pad, fine_audio, fine_times, fine_pad):
        B, N = boxes_s.shape[:2]
        S = len(SHIFTS)

        h = self.encode_fine(fine_audio, fine_pad, text_256, text_pad)

        log_w = torch.log1p((boxes_s[..., 1] - boxes_s[..., 0]).clamp(min=0.0)) / math.log(301.0)
        q_cand = self.src_emb(source) + self.width_proj(log_w.unsqueeze(-1))
        q_side = self.query_norm(q_cand.unsqueeze(2) + self.side_emb.weight.view(1, 1, 2, self.d))

        shifts = self.shifts.view(1, 1, 1, S)
        t_cand = boxes_s.unsqueeze(-1) + shifts
        dur = durations[:, None, None, None]

        s_orig = boxes_s[..., 0:1].unsqueeze(-1)
        e_orig = boxes_s[..., 1:2].unsqueeze(-1)
        in_range = (t_cand >= 0.0) & (t_cand <= dur)
        min_gap = torch.minimum(e_orig - s_orig, torch.ones_like(s_orig))
        start_ok = t_cand[:, :, 0:1, :] <= (e_orig - min_gap + 1e-4)
        end_ok = t_cand[:, :, 1:2, :] >= (s_orig + min_gap - 1e-4)
        legal = in_range & torch.cat([start_ok, end_ok], dim=2)
        legal[:, :, :, KEEP_IDX] = True

        M = N * 2 * S
        t_flat = t_cand.reshape(B, M, 1)
        ft = fine_times.unsqueeze(1)
        vtok = (~fine_pad).unsqueeze(1)
        sign = h.new_tensor([1.0, -1.0]).view(1, 1, 2, 1, 1)

        vl1, vr1, vt1 = self._pool_lr_contrast(h, ft, vtok, t_flat, self.w_narrow, B, N, S, sign)
        vl2, vr2, vt2 = self._pool_lr_contrast(h, ft, vtok, t_flat, self.w_wide, B, N, S, sign)

        keys = self.boundary_proj(torch.cat([vl1, vr1, vt1, vl2, vr2, vt2], dim=-1))
        logits = (keys * q_side.unsqueeze(3)).sum(dim=-1) / math.sqrt(self.d) + self.shift_bias.view(1, 1, 1, S)
        logits = logits.masked_fill(~legal, float("-inf"))
        return logits, legal
