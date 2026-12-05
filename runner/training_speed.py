"""Cache immutable inputs and batch the existing per-boundary contrastive objective."""
from functools import lru_cache
from types import MethodType

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from controlled import GridDataset
from span_utils import span_cxw_to_xx


def enable_cache(ds):
    base = ds.native if isinstance(ds, GridDataset) else ds
    if isinstance(ds, GridDataset):
        ds.audio = lru_cache(maxsize=1024)(ds.audio)
    else:
        base._get_audio_feat_by_vid = lru_cache(maxsize=1024)(base._get_audio_feat_by_vid)
    base._get_query_feat_by_qid = lru_cache(maxsize=4096)(base._get_query_feat_by_qid)


def batched_boundary(self, outputs, targets, indices, log=True):
    audio = F.normalize(outputs["bc_aud_proj"], dim=-1)
    text = F.normalize(outputs["bc_txt_proj"], dim=-1)
    batch, length, _ = audio.shape
    valid = outputs["audio_mask"].sum(1).long()
    spans = pad_sequence([s["spans"] for s in targets["span_labels"]], batch_first=True)
    edges = span_cxw_to_xx(spans).clamp(0,1)
    if "centers" in outputs:
        scale = outputs["duration"][:,None,None]
        sec = edges * scale
        usable = sec[...,1]-sec[...,0] >= 2 - 1e-4
        centers = outputs["centers"].contiguous()
        usable &= (centers.gather(1, valid[:,None]-1) + .5 >= 8)
        step = 1 if length < 2 or self.grid_rate == 1 else 2
        limits = [torch.searchsorted(centers,(sec+shift).flatten(1).contiguous()) for shift in (-3,0,3)]
        width = 3*step
    else:
        # Python round(float(x) * L) uses FP64 and ties to even.
        frame = (edges.double()*valid[:,None,None]).round().long()
        usable = ((frame[...,1]-frame[...,0]) >= 2) & (valid[:,None] >= 2*self.boundary_margin+2)
        width = self.boundary_margin
        limits = [(frame+shift).flatten(1) for shift in (-width,0,width)]
    left, pivot, right = [torch.minimum(v.clamp_min(0), valid[:,None]) for v in limits]
    is_start = torch.arange(pivot.shape[1],device=audio.device)%2 == 0
    inside_lo, inside_hi = torch.where(is_start,pivot,left), torch.where(is_start,right,pivot)
    outside_lo, outside_hi = torch.where(is_start,left,pivot), torch.where(is_start,pivot,right)
    active = usable.repeat_interleave(2,dim=1) & (inside_lo<inside_hi) & (outside_lo<outside_hi)
    offset = torch.arange(width,device=audio.device)
    rows = torch.arange(batch,device=audio.device)[:,None,None]
    def window(lo,hi):
        ix = lo[...,None]+offset
        return audio[rows,ix.clamp_max(length-1)], ix < hi[...,None]
    ins, in_mask = window(inside_lo,inside_hi)
    outs, out_mask = window(outside_lo,outside_hi)
    pooled = (ins*in_mask[...,None]).sum(-2) / in_mask.sum(-1,keepdim=True).clamp_min(1)
    pos = (F.normalize(pooled,dim=-1)*text[:,None]).sum(-1,keepdim=True)
    neg = (outs*text[:,None,None]).sum(-1).masked_fill(~out_mask,float("-inf"))
    logits = torch.cat((pos,neg),dim=-1)/self.boundary_contrast_temperature
    loss = -logits.log_softmax(-1)[...,0]
    return {"loss_boundary_contrast": (loss*active).sum()/active.sum().clamp_min(1)}


def enable_batched_boundary(criterion, rate):
    criterion.grid_rate = rate
    criterion.loss_boundary_contrast = MethodType(batched_boundary,criterion)
