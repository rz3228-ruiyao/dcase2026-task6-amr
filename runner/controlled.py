"""Physical-time variants of the released detector using its original trainable tensors."""
import random
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from basic_utils import l2_normalize_np_array
from qd_detr import inverse_sigmoid
from span_utils import span_cxw_to_xx, span_xx_to_cxw


class GridDataset:
    def __init__(self, native, exp):
        self.native, self.exp = native, exp
        self.data = native.data

    def __len__(self):
        return len(self.data)

    def audio(self, vid, duration):
        directory = Path(self.native.a_feat_dir)
        with np.load(directory / (vid + ".npz")) as f:
            anchors = f["features"][:int(duration)]
        if not len(anchors) or anchors.dtype != np.float32:
            raise ValueError(f"Missing FP32 anchors for {vid}")
        rate = 2 if self.exp in ("G2I", "G2R") else 1
        raw = anchors
        if self.exp == "W2":
            with np.load(directory.parent / "audio_2s_1hz" / (vid + ".npz")) as f:
                raw = f["features"]
            if raw.shape != anchors.shape or raw.dtype != np.float32:
                raise ValueError(f"Invalid two-second window grid for {vid}")
        if rate == 2:
            raw = np.empty((2 * len(anchors) - 1, 768), np.float32)
            raw[::2] = anchors
            if self.exp == "G2I":
                raw[1::2] = (anchors[:-1] + anchors[1:]) * np.float32(0.5)
            else:
                with np.load(directory.parent / "audio_2hz_odd" / (vid + ".npz")) as f:
                    odd = f["features"]
                if odd.shape != raw[1::2].shape or odd.dtype != np.float32:
                    raise ValueError(f"Invalid midpoint grid for {vid}")
                raw[1::2] = odd
        centers = 0.5 + torch.arange(len(raw), dtype=torch.float32) / rate
        edges = torch.cat((centers.new_zeros(1), (centers[1:] + centers[:-1])/2, centers.new_tensor([duration])))
        tef = torch.stack((edges[:-1], edges[1:]), -1) / duration
        features = torch.cat((torch.from_numpy(l2_normalize_np_array(raw)), tef), -1)
        return features, centers

    def __getitem__(self, i):
        m = self.data[i]
        duration = float(m["duration"])
        features, centers = self.audio(m["vid"], duration)
        d = dict(audio_feat=features, query_feat=self.native._get_query_feat_by_qid(m["qid"]))
        if self.native.load_labels:
            windows = list(m["relevant_windows"])
            if len(windows) > self.native.max_windows:
                random.shuffle(windows)
                windows = windows[:self.native.max_windows]
            d["span_labels"] = span_xx_to_cxw(torch.tensor(windows, dtype=torch.float32) / duration)
            start, end = windows[0]
            inside = (centers >= start) & (centers < end)
            pos = inside.nonzero().flatten().tolist()
            neg = (~inside).nonzero().flatten().tolist()
            selected = (random.sample(pos, 2) if len(pos) >= 2 else pos*2) or [0, 0]
            d.update(saliency_pos_labels=selected,
                     saliency_neg_labels=random.sample(neg, 2) if len(neg) >= 2 else selected,
                     saliency_all_labels=inside.numpy().astype(np.float32))
        return dict(meta=m, model_inputs=d)


def valid_encoder(self, src, mask=None, src_key_padding_mask=None, pos=None, **kwargs):
    # Both scans are causal. Reverse just the valid prefix before applying bwd.
    x = src.transpose(0, 1).contiguous()
    valid = ~src_key_padding_mask
    t = torch.arange(x.shape[1], device=x.device)[None]
    reverse = torch.where(valid, valid.sum(1)[:, None] - 1 - t, t)
    index = reverse[..., None].expand_as(x)
    for layer in self.layers:
        y = layer.bwd(x.gather(1, index)).gather(1, index)
        x = layer.norm(x + layer.fwd(x) + y).masked_fill(~valid[..., None], 0)
    return x.transpose(0, 1).contiguous()


def valid_text_mask(module, args, kwargs):
    # The per-sample text key mask already excludes pad for every valid audio row.
    # Native repeat(H,...) interleaves masks from other samples when B > 1.
    kwargs["attn_mask"] = None
    return args, kwargs


def pool_two_seconds(audio, mask, rate):
    width = 2 * rate
    pad = (-audio.shape[1]) % width
    rows = F.pad(audio, (0, 0, 0, pad)).unflatten(1, (-1, width))
    active = F.pad(mask.bool(), (0, pad)).unflatten(1, (-1, width))
    count = active.sum(2).clamp_min(1)
    feat = (rows[..., :-2] * active[..., None]).sum(2) / count[..., None]
    low = rows[:, :, 0, -2]
    high = rows[..., -1].gather(2, (count - 1)[..., None]).squeeze(2)
    return torch.cat([feat, low[..., None], high[..., None]], -1), active.any(2).float()


def attend_crop(head, hidden, spans, memory, centers, valid, duration):
    endpoints = span_cxw_to_xx(spans).clamp(0, 1) * duration[:, None, None]
    b, q, dim = hidden.shape
    # Sorted valid centers; use batched binary search before gathering local memory.
    keys = centers.masked_fill(~valid.bool(), float("inf")).contiguous()
    start = torch.searchsorted(keys, (endpoints[..., 0] - 10).contiguous())
    stop = torch.searchsorted(keys, (endpoints[..., 1] + 10).contiguous())
    start = torch.minimum(start, valid.sum(1).long()[:, None] - 1)
    length = (stop - start).clamp_min(1)
    offset = torch.arange(int(length.max()), device=memory.device)[None, None]
    index = (start[..., None] + offset).clamp_max(memory.shape[1] - 1)
    batch = torch.arange(b, device=memory.device)[:, None, None]
    crop = memory[batch, index]
    time = (centers[batch, index] - centers.gather(1, start)[..., None]).clamp(0, head.rel_pos_emb.num_embeddings - 1)
    lo, hi = time.floor().long(), time.ceil().long()
    crop = crop + torch.lerp(head.rel_pos_emb(lo), head.rel_pos_emb(hi), (time - lo)[..., None])
    crop = crop.reshape(b*q, -1, dim)
    pad = (offset >= length[..., None]).reshape(b*q, -1)
    state = hidden.reshape(b*q, 1, dim)
    for layer in head.layers:
        state = layer(state, crop, pad)
    delta = head.delta_scale * head.delta_head(state.reshape(b, q, dim)).tanh()
    result = spans + delta
    return torch.stack([result[..., 0].clamp(0, 1), result[..., 1].clamp(1e-3, 1)], -1)


class PhysicalDetector(nn.Module):
    def __init__(self, native, rate):
        super().__init__()
        self.native, self.rate = native, rate
        enc = native.transformer.encoder
        enc.forward = MethodType(valid_encoder, enc)
        for layer in native.transformer.t2v_encoder.layers:
            layer.self_attn.register_forward_pre_hook(valid_text_mask, with_kwargs=True)

    def encode(self, audio, mask, txt, txt_mask, tef, dn=(None, None)):
        m = self.native
        b = audio.shape[0]
        proj = m.position_embed
        freq = torch.arange(proj.num_pos_feats, device=audio.device)
        phase = tef[..., 1, None] * proj.scale / (proj.temperature ** (2*(freq//2)/proj.num_pos_feats))
        pos_a = torch.stack((phase[..., ::2].sin(), phase[..., 1::2].cos()), dim=-1).flatten(2)
        src = torch.cat([m.global_rep_token.expand(b, 1, -1), audio, txt], 1)
        pos = torch.cat([m.global_rep_pos.expand(b, 1, -1), pos_a, torch.zeros_like(txt)], 1)
        active = torch.cat([torch.ones_like(mask[:, :1]), mask, txt_mask], 1).bool()
        return m.transformer(src, ~active, m.query_embed.weight, pos, audio.shape[1],
                             dn_refpoints=dn[0], dn_attn_mask=dn[1])

    def forward(self, src_txt, src_txt_mask, src_aud, src_aud_mask, duration, targets=None):
        m = self.native
        audio, text = m.input_aud_proj(src_aud), m.input_txt_proj(src_txt)
        tef = src_aud[..., -2:]
        dna = (None, None, None, None)
        if self.training:
            dna = m._build_dn_queries(targets["span_labels"], len(duration), duration.device)
        hs, ref, mem, glob = self.encode(audio, src_aud_mask, text, src_txt_mask, tef, (dna[0], dna[3]))
        _, _, neg_mem, neg_global = self.encode(audio, src_aud_mask, text.roll(-1, 0), src_txt_mask.roll(-1, 0), tef)
        scores = m.class_embed(hs)
        coords = (m.span_embed(hs) + inverse_sigmoid(ref)).sigmoid()
        nq = m.num_queries
        cls, spans = scores[-1, :, :nq], coords[-1, :, :nq]
        out = dict(pred_logits=cls, pred_spans=spans, audio_mask=src_aud_mask,
                   aux_outputs=[dict(pred_logits=c[:, :nq], pred_spans=s[:, :nq]) for c,s in zip(scores[:-1],coords[:-1])])
        if dna[0] is not None:
            out.update(dn_pred_logits=scores[-1, :, nq:], dn_pred_spans=coords[-1, :, nq:],
                       dn_valid=dna[1].T, dn_target_gt=dna[2].T)
        out["saliency_scores"] = (m.saliency_proj1(mem) * m.saliency_proj2(glob)[:, None]).sum(-1) / m.hidden_dim**0.5
        out["saliency_scores_neg"] = (m.saliency_proj1(neg_mem) * m.saliency_proj2(neg_global)[:, None]).sum(-1) / m.hidden_dim**0.5
        mean_txt = (text * src_txt_mask[..., None]).sum(1) / src_txt_mask.sum(1)[:, None]
        out.update(bc_aud_proj=m.boundary_contrast_aud_proj(mem), bc_txt_proj=m.boundary_contrast_txt_proj(mean_txt))
        centers = (0.5 + torch.arange(src_aud.shape[1], device=mem.device)/self.rate).expand(len(duration), -1)
        xs = span_cxw_to_xx(spans.detach()).clamp(0, 1) * duration[:, None, None]
        sel = ((centers[:, None] >= xs[..., :1]) & (centers[:, None] < xs[..., 1:]) & src_aud_mask[:, None].bool())
        pooled = torch.bmm(sel.float(), mem) / sel.sum(2, keepdim=True).clamp_min(1)
        sim = (F.normalize(m.span_rerank_proj(pooled), dim=-1) * F.normalize(m.text_rerank_proj(mean_txt), dim=-1)[:, None]).sum(-1)
        out["sim_scores"] = sim
        out["pred_spans_cascade"] = attend_crop(m.cascade_refine, hs[-1, :, :nq].detach(), spans.detach(), mem,
                                                centers, src_aud_mask, duration)
        out.update(centers=centers, duration=duration, seconds=(tef[..., 1]-tef[..., 0])*duration[:, None])
        if self.training:
            coarse, cmask = pool_two_seconds(src_aud, src_aud_mask, self.rate)
            ch, cr, _, _ = self.encode(m.input_aud_proj(coarse), cmask, m.input_txt_proj(src_txt),
                                       src_txt_mask, coarse[..., -2:])
            out["coarse_outputs"] = dict(pred_logits=m.class_embed(ch[-1]), pred_spans=(m.span_embed(ch[-1])+inverse_sigmoid(cr[-1])).sigmoid())
        else:
            prob = (m.span_rerank_alpha*cls.softmax(-1)[..., 0] + (1-m.span_rerank_alpha)*(sim+1)/2).clamp(1e-6, 1-1e-6)
            out.update(pred_spans=out["pred_spans_cascade"], pred_logits=torch.stack((prob.log(), (1-prob).log()), -1))
        return out


def physical_saliency(self, outputs, targets, indices):
    valid = outputs["audio_mask"]
    s, neg = outputs["saliency_scores"], outputs["saliency_scores_neg"]
    # Binary GT makes only rank=1 contribute in the native sum over ranks 1..11.
    positive = targets["saliency_all_labels"]
    active = positive.any(1)
    all_scores = torch.cat((s, neg), 1).masked_fill(~valid.bool().repeat(1, 2), -1000.0)
    log_prob = F.log_softmax(all_scores / 0.5, dim=1)[:, :s.shape[1]]
    rank = -(log_prob * positive).sum(1) / positive.sum(1).clamp_min(1)
    hinge = (self.saliency_margin + s.gather(1, targets["saliency_neg_labels"])
             - s.gather(1, targets["saliency_pos_labels"])).clamp_min(0).mean(1)*2
    negative = (F.softplus(neg)*outputs["seconds"]*valid).sum(1)
    return {"loss_saliency": ((hinge + rank/12)*active + negative).mean()}


def physical_boundary(self, outputs, targets, indices, log=True):
    centers = outputs["centers"]
    audio = F.normalize(outputs["bc_aud_proj"], dim=-1)
    txt = F.normalize(outputs["bc_txt_proj"], dim=-1)
    valid = outputs["audio_mask"].bool()
    losses = []
    for i, target in enumerate(targets["span_labels"]):
        windows = span_cxw_to_xx(target["spans"]).clamp(0, 1)*outputs["duration"][i]
        c = centers[i]
        if float(c[valid[i]][-1]) + 0.5 < 8:
            continue
        for start, end in windows:
            if float(end-start) < 2 - 1e-4:
                continue
            for t, is_start in ((start, True), (end, False)):
                left = valid[i] & (c >= t-3) & (c < t)
                right = valid[i] & (c >= t) & (c < t+3)
                inside, outside = (right, left) if is_start else (left, right)
                if not bool(inside.any() and outside.any()):
                    continue
                positive = F.normalize(audio[i,inside].mean(0), dim=0)
                vectors = torch.cat((positive[None], audio[i,outside]), 0)
                losses.append(-F.log_softmax((vectors @ txt[i])/self.boundary_contrast_temperature, 0)[0])
    return {"loss_boundary_contrast": torch.stack(losses).mean() if losses else audio.sum()*0}


def configure_losses(criterion):
    criterion.loss_saliency = MethodType(physical_saliency, criterion)
    criterion.loss_boundary_contrast = MethodType(physical_boundary, criterion)
