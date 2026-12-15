"""Boundary targets, reference loss and expected-shift decoding."""
import random
import numpy as np
import torch
from torch.nn import functional as F

from reranker import common as rr_common
from .model import KEEP_IDX, SHIFTS, MinimalDualScaleRefiner
from upstream.kaist.src.span_utils import generalized_temporal_iou, span_xx_to_cxw

IOU_THRESH = 0.4
W_CE = 1.0
W_GIOU = 1.0
W_L1 = 5.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def prepare_rows(items):
    rows = []
    for it in items:
        dur = float(it["duration"])
        windows = it["windows"]
        base_xx, tgt_xx, best_ious = [], [], []
        for bx in it["boxes"]:
            s = max(0.0, min(dur, float(bx[0])))
            e = max(s, min(dur, float(bx[1])))
            base_xx.append([s, e])
            ious = [rr_common.iou([s, e], g) for g in windows]
            bi = int(np.argmax(ious))
            best_ious.append(float(ious[bi]))
            gs = max(0.0, min(dur, float(windows[bi][0])))
            ge = max(gs, min(dur, float(windows[bi][1])))
            tgt_xx.append([gs, ge])

        rows.append(dict(
            qid=it["qid"], vid=it["vid"], duration=dur,
            windows=windows, boxes=it["boxes"],
            score=it["score"].float(), source=it["source"].long(),
            base_xx=torch.tensor(base_xx, dtype=torch.float32),
            tgt_xx=torch.tensor(tgt_xx, dtype=torch.float32),
            best_iou=torch.tensor(best_ious, dtype=torch.float32),
        ))
    return rows

def compute_loss(logits, legal, boxes_s, tgt_xx, durations, cmask, best_iou, shifts_buf):
    pos = cmask & (best_iou >= IOU_THRESH)
    if not bool(pos.any()):
        z = logits.sum() * 0.0
        return z, dict(ce=0.0, giou=0.0, l1=0.0)

    logits_p = logits[pos].float()
    legal_p = legal[pos]
    bx_p = boxes_s[pos]
    gt_p = tgt_xx[pos]
    dur_p = durations[:, None].expand_as(cmask)[pos]

    diff_int = torch.round(gt_p - bx_p).long()
    cls_idx = diff_int + KEEP_IDX
    in_set = (cls_idx >= 0) & (cls_idx < len(SHIFTS))
    cls_safe = cls_idx.clamp(0, len(SHIFTS) - 1)
    is_legal = legal_p.gather(-1, cls_safe.unsqueeze(-1)).squeeze(-1)
    valid = in_set & is_legal
    labels = cls_safe.masked_fill(~valid, -100)

    if bool(valid.any()):
        loss_ce = F.cross_entropy(logits_p.reshape(-1, len(SHIFTS)), labels.reshape(-1), ignore_index=-100)
    else:
        loss_ce = logits_p.sum() * 0.0

    probs = logits_p.softmax(dim=-1)
    delta_soft = (probs * shifts_buf.view(1, 1, -1)).sum(dim=-1)
    pred_xx = bx_p + delta_soft
    pred_s = pred_xx[:, 0].clamp(min=0.0)
    pred_e = torch.minimum(pred_xx[:, 1], dur_p)
    pred_s = torch.minimum(pred_s, pred_e)
    pred_xx_norm = torch.stack([pred_s, pred_e], dim=-1) / dur_p.unsqueeze(-1)
    gt_xx_norm = gt_p / dur_p.unsqueeze(-1)

    loss_giou = (1.0 - torch.diag(generalized_temporal_iou(pred_xx_norm, gt_xx_norm))).mean()
    loss_l1 = F.l1_loss(span_xx_to_cxw(pred_xx_norm), span_xx_to_cxw(gt_xx_norm))
    total = W_CE * loss_ce + W_GIOU * loss_giou + W_L1 * loss_l1
    return total, dict(ce=float(loss_ce.item()), giou=float(loss_giou.item()), l1=float(loss_l1.item()))

def decode_soft_boxes(rows, probs_list):
    out_boxes = []
    shift_counts = {int(s): 0 for s in SHIFTS}
    src_moved = {0: 0, 1: 0}
    src_tot = {0: 0, 1: 0}
    for r, probs in zip(rows, probs_list):
        dur = float(r["duration"])
        bxs = []
        for idx_c, (bx, pr) in enumerate(zip(r["boxes"], probs)):
            s0, e0 = float(bx[0]), float(bx[1])
            src = int(r["source"][idx_c].item())
            src_tot[src] += 1
            ds = float(np.dot(pr[0], SHIFTS))
            de = float(np.dot(pr[1], SHIFTS))
            ns = float(np.rint(np.clip(s0 + ds, 0.0, dur)))
            ne = float(np.rint(np.clip(e0 + de, 0.0, dur)))
            if ne < ns:
                ns, ne = s0, e0
            d0, d1 = int(round(ns - s0)), int(round(ne - e0))
            for dv in (d0, d1):
                if dv in shift_counts:
                    shift_counts[dv] += 1
            if d0 != 0 or d1 != 0:
                src_moved[src] += 1
            bxs.append([int(round(ns)), int(round(ne))])
        out_boxes.append(bxs)
    tot = max(sum(shift_counts.values()), 1)
    stats = dict(
        shift_pct={str(k): round(100.0 * v / tot, 2) for k, v in shift_counts.items()},
        decoder_moved_pct=round(100.0 * src_moved[0] / max(src_tot[0], 1), 2),
        saliency_moved_pct=round(100.0 * src_moved[1] / max(src_tot[1], 1), 2),
    )
    return out_boxes, stats
