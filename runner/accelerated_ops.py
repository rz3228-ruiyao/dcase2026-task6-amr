"""Batch the KAIST denoising and matching arithmetic without changing Gaussian draws."""
from types import MethodType

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from scipy.optimize import linear_sum_assignment

from qd_detr import inverse_sigmoid
from span_utils import span_cxw_to_xx


def dn_queries(self, labels, bs, device):
    if not self.use_dn or labels is None:
        return None,None,None,None
    spans=[item["spans"] for item in labels]
    lengths=[len(s) for s in spans]
    n=max(lengths,default=0)
    if n==0:
        return None,None,None,None
    m=self.dn_num_groups
    # Match the native Philox offsets and next dropout mask, including uneven GT counts.
    draws=[torch.stack([torch.randn(k,device=device) for _ in range(2*m)]).reshape(m,2,k).permute(2,0,1)
           if k else torch.empty(0,m,2,device=device) for k in lengths]
    noise=pad_sequence(draws,batch_first=True).transpose(1,2)
    clean=pad_sequence(spans,batch_first=True)[:,None]
    slots=torch.arange(n,device=device)
    valid=(slots[None,:] < torch.tensor(lengths,device=device)[:,None])[:,None].expand(bs,m,n)
    scale=clean.new_tensor([self.dn_noise_scale_cx,self.dn_noise_scale_w])
    ref=torch.where(valid[...,None],(clean+noise*scale).clamp(.001,.999),clean.new_tensor([.5,.1]))
    target_idx=(valid*slots).flatten(1).T.contiguous()
    count=self.num_queries+m*n
    dn=torch.arange(count,device=device)>=self.num_queries
    return inverse_sigmoid(ref.flatten(1,2).transpose(0,1).contiguous()),valid.flatten(1).T.contiguous(),target_idx,dn[:,None]!=dn[None,:]


def giou(a,b):
    a,b=span_cxw_to_xx(a.float()),span_cxw_to_xx(b.float())
    inter=(torch.minimum(a[...,1],b[...,1])-torch.maximum(a[...,0],b[...,0])).clamp_min(0)
    union=(a[...,1]-a[...,0])+(b[...,1]-b[...,0])-inter
    hull=(torch.maximum(a[...,1],b[...,1])-torch.minimum(a[...,0],b[...,0])).clamp_min(0)
    return inter/union-(hull-union)/hull


def dn_loss(self, outputs, targets, indices, log=True):
    if "dn_pred_spans" not in outputs:
        zero=outputs["pred_spans"].sum()*0
        return dict(loss_dn_span=zero,loss_dn_giou=zero,loss_dn_label=zero)
    active=outputs["dn_valid"]
    pred=outputs["dn_pred_spans"][active]
    spans=pad_sequence([r["spans"] for r in targets["span_labels"]],batch_first=True)
    selected=spans.gather(1,outputs["dn_target_gt"][...,None].expand(-1,-1,2))[active]
    cls=torch.where(active,self.foreground_label,self.background_label)
    label=F.cross_entropy(outputs["dn_pred_logits"].transpose(1,2),cls,self.empty_weight)
    return dict(loss_dn_span=F.l1_loss(pred,selected,reduction="none").mean(1).mean(),
                loss_dn_giou=(1-giou(pred,selected)).mean(),loss_dn_label=label)


@torch.no_grad()
def match(self, outputs, targets):
    spans=[r["spans"] for r in targets["span_labels"]]
    gt=pad_sequence(spans,batch_first=True)
    pred=outputs["pred_spans"]
    cost=self.cost_span*torch.cdist(pred,gt,p=1)-self.cost_giou*giou(pred[:,:,None],gt[:,None])
    cost=cost-self.cost_class*outputs["pred_logits"].softmax(-1)[...,self.foreground_label,None]
    cost=cost.cpu().numpy()
    pairs=[linear_sum_assignment(row[:,:len(s)]) for row,s in zip(cost,spans)]
    return [(torch.from_numpy(q),torch.from_numpy(g)) for q,g in pairs]


def install(native,criterion):
    native._build_dn_queries=MethodType(dn_queries,native)
    criterion.loss_dn=MethodType(dn_loss,criterion)
    criterion.matcher.forward=MethodType(match,criterion.matcher)


def float_outputs(value):
    if isinstance(value,dict):
        return {key:float_outputs(v) for key,v in value.items()}
    if isinstance(value,list):
        return [float_outputs(v) for v in value]
    return value.float() if torch.is_tensor(value) and value.dtype==torch.bfloat16 else value
