"""Self-contained training & evaluation script for MinimalDualScaleRefiner inside dcase2026-task6-amr.

Uses only this repository's existing modules (`reranker/common.py`, `reranker/final_dedup.py`,
`upstream/kaist/src/span_utils.py`) without modifying any existing repo files.

Usage (from repository root or inside `dualscale_refiner/`):
  # Evaluate saved 3-seed checkpoints on full 1,347 CASTELLA dev-test:
  python -B dualscale_refiner/train_and_eval.py --eval-only

  # Train all 3 seeds from scratch:
  python -B dualscale_refiner/train_and_eval.py
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
WORKSPACE = REPO.parent


def _resolve_dcase_root(cli_root=None):
    if cli_root:
        return Path(cli_root)
    if os.environ.get("DCASE_ROOT"):
        return Path(os.environ["DCASE_ROOT"])
    cand = WORKSPACE / "local_repro_kaist_reranker/dcase_root_trimmed"
    if cand.is_dir():
        return cand
    return Path("D:/DCASE2026_Task6")


def _resolve_fine_dir(cli_fine=None, dcase_root=None):
    if cli_fine:
        return Path(cli_fine)
    if os.environ.get("FINE_160MS_DIR"):
        return Path(os.environ["FINE_160MS_DIR"])
    candidates = []
    if dcase_root is not None:
        candidates.append(Path(dcase_root) / "assets/castella/m2d_fine_160ms")
    candidates.append(WORKSPACE / "AMR-temporal-scale-saliency-reuse/features/castella/m2d_fine_160ms")
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


# Ensure repo modules are importable cleanly without touching existing files
if not os.environ.get("DCASE_ROOT"):
    os.environ["DCASE_ROOT"] = str(_resolve_dcase_root())
sys.path.insert(0, str(REPO / "reranker"))
sys.path.insert(0, str(REPO / "upstream/kaist/src"))
sys.path.insert(0, str(PKG))

import common as rr_common
import final_dedup as rr_dedup
from model import KEEP_IDX, SHIFTS, MinimalDualScaleRefiner
from span_utils import generalized_temporal_iou, span_xx_to_cxw

SEEDS = (2023, 42, 17)
W_NARROW = 0.5
W_WIDE = 1.2
IOU_THRESH = 0.4
EPOCHS = 15
BATCH_SIZE = 8
GRAD_ACCUM = 2
EVAL_BATCH_SIZE = 16
LR = 1e-4
WD = 1e-3
GRAD_CLIP = 1.0
W_CE = 1.0
W_GIOU = 1.0
W_L1 = 5.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def preload_fine_features(vids, fine_dir):
    t0 = time.time()
    cache = {}
    for vid in sorted(vids):
        with np.load(fine_dir / f"{vid}.npz", allow_pickle=False) as z:
            cache[vid] = (
                torch.from_numpy(z["features"].astype(np.float16)),
                torch.from_numpy(z["timestamps_s"].astype(np.float32)),
                torch.from_numpy(z["valid_frames"].astype(np.int16)),
            )
    print(f"[fine_cache] loaded {len(cache)} recordings into RAM in {time.time() - t0:.1f}s", flush=True)
    return cache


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


def collate_batch(batch, txt_map, fine_cache, device):
    B = len(batch)
    max_n = max(len(r["boxes"]) for r in batch)
    max_lt = max(len(txt_map[r["qid"]]) for r in batch)

    fine_list = []
    max_lf = 1
    for r in batch:
        dur = r["duration"]
        feat, times, vframes = fine_cache[r["vid"]]
        keep = (times >= 0.0) & (times < dur) & (vframes > 0)
        f_i, t_i = feat[keep], times[keep]
        fine_list.append((f_i, t_i))
        max_lf = max(max_lf, len(f_i))

    source = torch.zeros(B, max_n, dtype=torch.long)
    cmask = torch.zeros(B, max_n, dtype=torch.bool)
    boxes_s = torch.zeros(B, max_n, 2, dtype=torch.float32)
    tgt_xx = torch.zeros(B, max_n, 2, dtype=torch.float32)
    best_iou = torch.zeros(B, max_n, dtype=torch.float32)
    durations = torch.zeros(B, dtype=torch.float32)

    text_256 = torch.zeros(B, max_lt, 256, dtype=torch.float32)
    text_pad = torch.ones(B, max_lt, dtype=torch.bool)
    fine_audio = torch.zeros(B, max_lf, 768, dtype=torch.float32)
    fine_times = torch.full((B, max_lf), -1.0, dtype=torch.float32)
    fine_pad = torch.ones(B, max_lf, dtype=torch.bool)

    for i, r in enumerate(batch):
        k = len(r["boxes"])
        source[i, :k] = r["source"]
        cmask[i, :k] = True
        boxes_s[i, :k] = r["base_xx"]
        tgt_xx[i, :k] = r["tgt_xx"]
        best_iou[i, :k] = r["best_iou"]
        durations[i] = r["duration"]

        t = txt_map[r["qid"]].float()
        text_256[i, :len(t)] = t
        text_pad[i, :len(t)] = False

        f_i, t_i = fine_list[i]
        fine_audio[i, :len(f_i)] = f_i.float()
        fine_times[i, :len(f_i)] = t_i
        fine_pad[i, :len(f_i)] = False

    return (
        source.to(device), cmask.to(device), boxes_s.to(device),
        tgt_xx.to(device), best_iou.to(device), durations.to(device),
        text_256.to(device), text_pad.to(device),
        fine_audio.to(device), fine_times.to(device), fine_pad.to(device),
    )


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
        orange_moved_pct=round(100.0 * src_moved[0] / max(src_tot[0], 1), 2),
        green_moved_pct=round(100.0 * src_moved[1] / max(src_tot[1], 1), 2),
    )
    return out_boxes, stats


def eval_rule_g(rows, boxes_list, do_dedup=False, orange_only=False, with_map=True):
    items_e, scores_e = [], []
    for r, bxs in zip(rows, boxes_list):
        if orange_only:
            k_o = min(10, len(bxs))
            b_use, s_use, src_use = bxs[:k_o], r["score"][:k_o].tolist(), r["source"][:k_o]
        else:
            b_use, s_use, src_use = bxs, r["score"].tolist(), r["source"]
        it = dict(qid=r["qid"], vid=r["vid"], duration=r["duration"],
                  windows=r["windows"], boxes=b_use, source=src_use)
        if do_dedup:
            it, s_use = rr_dedup.dedup(it, s_use)
        items_e.append(it)
        scores_e.append(s_use)

    m, per = rr_common.evaluate(items_e, scores_e, with_map=with_map)
    r1_05 = 0
    s_tot = s_r1 = s_o10 = 0
    l_tot = l_r1 = l_o10 = 0
    for it, sc in zip(items_e, scores_e):
        order = rr_common.top10(list(sc))
        top_boxes = [it["boxes"][i] for i in order]
        top1 = top_boxes[0]
        if any(rr_common.iou(top1, g) >= 0.5 - 1e-12 for g in it["windows"]):
            r1_05 += 1
        for g in it["windows"]:
            gl = float(g[1]) - float(g[0])
            h1 = int(rr_common.iou(top1, g) >= 0.7 - 1e-12)
            h10 = int(any(rr_common.iou(tb, g) >= 0.7 - 1e-12 for tb in top_boxes))
            if gl <= 5.0 + 1e-9:
                s_tot += 1; s_r1 += h1; s_o10 += h10
            else:
                l_tot += 1; l_r1 += h1; l_o10 += h10

    m["r1_05"] = round(100.0 * r1_05 / len(items_e), 2)
    m["r1"] = round(m["r1"], 2)
    if with_map:
        m["mAP"] = round(m["mAP"], 2)
    extra = dict(
        short_le5s=dict(r1_pct=round(100.0 * s_r1 / s_tot, 2), oracle10_pct=round(100.0 * s_o10 / s_tot, 2)),
        long_gt5s=dict(r1_pct=round(100.0 * l_r1 / l_tot, 2), oracle10_pct=round(100.0 * l_o10 / l_tot, 2)),
    )
    return m, extra, per


@torch.inference_mode()
def predict_probs(model, rows, txt_map, fine_cache, device):
    model.eval()
    probs_list = []
    loss_sum = 0.0
    n_b = 0
    for i in range(0, len(rows), EVAL_BATCH_SIZE):
        batch = rows[i:i + EVAL_BATCH_SIZE]
        (source, cmask, boxes_s, tgt_xx, best_iou, durations,
         text_256, text_pad, fine_audio, fine_times, fine_pad) = collate_batch(batch, txt_map, fine_cache, device)
        with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=torch.bfloat16):
            logits, legal = model(source, boxes_s, durations, text_256, text_pad, fine_audio, fine_times, fine_pad)
        loss, _ = compute_loss(logits, legal, boxes_s, tgt_xx, durations, cmask, best_iou, model.shifts)
        loss_sum += float(loss.item())
        n_b += 1
        pr = logits.float().softmax(dim=-1).cpu().numpy()
        for j, r in enumerate(batch):
            probs_list.append(pr[j, :len(r["boxes"])])
    return probs_list, round(loss_sum / max(n_b, 1), 4)


def flips(per_a, per_b):
    g = sum(1 for a, b in zip(per_a, per_b) if a["first"] == 0 and b["first"] == 1)
    l = sum(1 for a, b in zip(per_a, per_b) if a["first"] == 1 and b["first"] == 0)
    return dict(gained=g, lost=l, net=g - l)


def eval_seed_ckpt(seed, model, test_rows, txt_test, fine_cache, device, dcase_root):
    _, _, test_base_per = eval_rule_g(test_rows, [r["boxes"] for r in test_rows], do_dedup=False, with_map=False)
    t_probs, t_loss = predict_probs(model, test_rows, txt_test, fine_cache, device)
    t_bxs, t_stats = decode_soft_boxes(test_rows, t_probs)
    m_raw, ex_raw, per_raw = eval_rule_g(test_rows, t_bxs, do_dedup=False, with_map=True)
    m_dd, ex_dd, _ = eval_rule_g(test_rows, t_bxs, do_dedup=True, with_map=True)
    m_k, _, _ = eval_rule_g(test_rows, t_bxs, do_dedup=False, orange_only=True, with_map=True)

    rr_path = dcase_root / f"runs/rerank_v2/runs/FINAL_RRpoint_s{seed}/test_scores.json"
    m_rr1a = None
    if rr_path.is_file():
        rr_d = json.loads(rr_path.read_text(encoding="utf8"))
        rr_map = dict(zip(rr_d["qids"], rr_d["scores"]))
        rr_items, rr_scores = [], []
        for r, bxs in zip(test_rows, t_bxs):
            it = dict(qid=r["qid"], vid=r["vid"], duration=r["duration"],
                      windows=r["windows"], boxes=bxs, source=r["source"])
            it_d, sc_d = rr_dedup.dedup(it, rr_map[r["qid"]])
            rr_items.append(it_d); rr_scores.append(sc_d)
        m_rr1a, _ = rr_common.evaluate(rr_items, rr_scores, with_map=True)
        m_rr1a = {k: round(m_rr1a[k], 2) if isinstance(m_rr1a[k], float) else m_rr1a[k]
                  for k in ("first", "r1", "top10", "pool_cover", "mAP")}

    return dict(
        test_loss=t_loss,
        stats=t_stats,
        rule_G_raw=dict(metrics=m_raw, extra=ex_raw, flips=flips(test_base_per, per_raw)),
        rule_G_dedup=dict(metrics=m_dd, extra=ex_dd),
        rule_K=dict(metrics=m_k),
        rr_1a_orig_scores=m_rr1a,
    )


def run_seed(seed, rows_by_split, txt_maps, fine_cache, device, ckpt_dir, res_dir, dcase_root,
             eval_only=False, skip_existing=False):
    t0_s = time.time()
    set_seed(seed)
    model = MinimalDualScaleRefiner(
        fine_dim=768, txt_dim=256, d=128, nhead=4,
        input_dropout=0.35, dropout=0.2, w_narrow=W_NARROW, w_wide=W_WIDE,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ckpt_path = ckpt_dir / f"minimal_dualscale_s{seed}.pth"
    best = None
    history = []

    do_train = (not eval_only) and (not (skip_existing and ckpt_path.is_file()))
    if do_train:
        train_rows, val_rows = rows_by_split["train"], rows_by_split["val"]
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        rng = random.Random(seed)
        print(f"\n================ Training Seed {seed} (params={n_params:,}) ================", flush=True)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            opt.zero_grad()
            tr_tot = steps = micro = 0
            for i in range(0, len(order), BATCH_SIZE):
                batch = [train_rows[j] for j in order[i:i + BATCH_SIZE]]
                (source, cmask, boxes_s, tgt_xx, best_iou, durations,
                 text_256, text_pad, fine_audio, fine_times, fine_pad) = collate_batch(
                    batch, txt_maps["train"], fine_cache, device
                )
                with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=torch.bfloat16):
                    logits, legal = model(source, boxes_s, durations, text_256, text_pad, fine_audio, fine_times, fine_pad)
                loss, _ = compute_loss(logits, legal, boxes_s, tgt_xx, durations, cmask, best_iou, model.shifts)
                (loss / GRAD_ACCUM).backward()
                tr_tot += float(loss.item()); steps += 1; micro += 1
                if micro % GRAD_ACCUM == 0 or (i + BATCH_SIZE) >= len(order):
                    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    opt.step()
                    opt.zero_grad()

            val_probs, val_loss = predict_probs(model, val_rows, txt_maps["val"], fine_cache, device)
            bxs_soft, st_soft = decode_soft_boxes(val_rows, val_probs)
            m_soft, _, _ = eval_rule_g(val_rows, bxs_soft, do_dedup=False, with_map=True)
            history.append(dict(epoch=epoch, tr_loss=round(tr_tot / steps, 4), val_loss=val_loss, val_soft=m_soft))
            if best is None or (m_soft["first"], m_soft["mAP"]) > (best["metrics"]["first"], best["metrics"]["mAP"]):
                best = dict(epoch=epoch, metrics=m_soft, stats=st_soft, val_loss=val_loss)
                torch.save(model.state_dict(), ckpt_path)
            print(f"  Ep {epoch:02d} | tr={tr_tot/steps:.3f} val={val_loss:.3f} | "
                  f"val: {m_soft['first']}/352 ({m_soft['r1']:.2f}%) top10={m_soft['top10']} mAP={m_soft['mAP']:.2f}",
                  flush=True)
    elif skip_existing and ckpt_path.is_file() and not eval_only:
        print(f"\n[skip-existing] Seed {seed}: loading existing {ckpt_path.name}", flush=True)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    res = eval_seed_ckpt(seed, model, rows_by_split["test"], txt_maps["test"], fine_cache, device, dcase_root)
    m_raw = res["rule_G_raw"]["metrics"]
    m_dd = res["rule_G_dedup"]["metrics"]
    m_rr = res["rr_1a_orig_scores"]
    rr_str = f" | RR-1a={m_rr['first']}/{m_rr['mAP']:.2f}" if m_rr else ""
    print(f"[TEST s{seed}] RuleG raw: First={m_raw['first']} ({m_raw['r1']:.2f}%) R1@0.5={m_raw['r1_05']:.2f}% "
          f"Top10={m_raw['top10']} Cover={m_raw['pool_cover']} mAP={m_raw['mAP']:.2f} (dedup {m_dd['mAP']:.2f}){rr_str}",
          flush=True)

    seed_summary = dict(seed=seed, seconds=round(time.time() - t0_s, 1), trainable_params=n_params,
                        val_best=best, test_res=res, history=history)
    if do_train:
        (res_dir / f"s{seed}_summary.json").write_text(json.dumps(seed_summary, indent=2), encoding="utf8")
    return seed_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true", help="Evaluate saved checkpoints on test without retraining")
    ap.add_argument("--skip-existing", action="store_true", help="Skip training for seeds whose checkpoint already exists")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="Seed list (default: 2023 42 17)")
    ap.add_argument("--dcase-root", type=str, default=None, help="Override DCASE_ROOT")
    ap.add_argument("--fine-dir", type=str, default=None, help="Directory with 160 ms fine feature .npz files")
    ap.add_argument("--cache-dir", type=str, default=str(PKG / "cache"), help="Directory with memory_w2.0_*.pt & txt256_*.pt")
    ap.add_argument("--ckpt-dir", type=str, default=str(PKG / "checkpoints"), help="Checkpoint directory")
    ap.add_argument("--res-dir", type=str, default=str(PKG / "results"), help="Output results directory")
    args = ap.parse_args()

    seeds = tuple(args.seeds)
    dcase_root = _resolve_dcase_root(args.dcase_root)
    fine_dir = _resolve_fine_dir(args.fine_dir, dcase_root)
    cache_dir = Path(args.cache_dir)
    ckpt_dir = Path(args.ckpt_dir)
    res_dir = Path(args.res_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    need_train = (not args.eval_only) and any(
        not (args.skip_existing and (ckpt_dir / f"minimal_dualscale_s{s}.pth").is_file()) for s in seeds
    )
    splits = ("train", "val", "test") if need_train else ("test",)
    rows_by_split, txt_maps = {}, {}
    for sp in splits:
        mem_pt = cache_dir / f"memory_w2.0_{sp}.pt"
        if not mem_pt.is_file():
            alt_mem = dcase_root / f"runs/rerank_v2/inputs/memory_w2.0_{sp}.pt"
            if alt_mem.is_file():
                mem_pt = alt_mem
            else:
                raise FileNotFoundError(f"Missing {mem_pt} (also checked {alt_mem})")
        txt_pt = cache_dir / f"txt256_{sp}.pt"
        if not txt_pt.is_file():
            raise FileNotFoundError(
                f"Missing {txt_pt}. Build it from memory_w2.0_*.pt and system3_seed2023.pth via:\n"
                f"  python -B dualscale_refiner/build_txt256.py --kaist-ckpt <path/to/system3_seed2023.pth> "
                f"--memory-dir {mem_pt.parent} --out-dir {cache_dir}"
            )
        rows_by_split[sp] = prepare_rows(torch.load(mem_pt, weights_only=False))
        txt_maps[sp] = torch.load(txt_pt, weights_only=False)
    vids = {r["vid"] for sp in splits for r in rows_by_split[sp]}
    fine_cache = preload_fine_features(vids, fine_dir)

    summaries = {
        str(s): run_seed(s, rows_by_split, txt_maps, fine_cache, device, ckpt_dir, res_dir, dcase_root,
                         eval_only=args.eval_only, skip_existing=args.skip_existing)
        for s in seeds
    }

    def avg_k(rule_key, fn=np.mean):
        vals = [summaries[str(s)]["test_res"][rule_key]["metrics"] for s in seeds]
        return {k: round(float(fn([v[k] for v in vals])), 2)
                for k in ("first", "r1", "r1_05", "top10", "pool_cover", "mAP")}

    def avg_ex(grp, k):
        return round(float(np.mean([summaries[str(s)]["test_res"]["rule_G_raw"]["extra"][grp][k] for s in seeds])), 2)

    rr_vals = [summaries[str(s)]["test_res"]["rr_1a_orig_scores"] for s in seeds if summaries[str(s)]["test_res"]["rr_1a_orig_scores"] is not None]
    rr_mean = (
        {k: round(float(np.mean([v[k] for v in rr_vals])), 2) for k in ("first", "r1", "top10", "pool_cover", "mAP")}
        | {"n_seeds": len(rr_vals)}
        if rr_vals else None
    )
    report = dict(
        mode="eval_only" if args.eval_only else "train_and_eval",
        n_seeds=len(seeds),
        seeds=list(seeds),
        seconds=round(time.time() - t0, 1),
        trainable_params=summaries[str(seeds[0])]["trainable_params"],
        test_mean=dict(
            rule_G_raw=avg_k("rule_G_raw", np.mean),
            rule_G_dedup=avg_k("rule_G_dedup", np.mean),
            rule_K=avg_k("rule_K", np.mean),
            rr_1a_orig_scores=rr_mean,
        ),
        test_std=dict(
            rule_G_raw=avg_k("rule_G_raw", np.std),
            rule_G_dedup=avg_k("rule_G_dedup", np.std),
        ),
        test_duration_raw=dict(
            short_le5s_r1=avg_ex("short_le5s", "r1_pct"),
            short_le5s_o10=avg_ex("short_le5s", "oracle10_pct"),
            long_gt5s_r1=avg_ex("long_gt5s", "r1_pct"),
            long_gt5s_o10=avg_ex("long_gt5s", "oracle10_pct"),
        ),
        per_seed={
            str(s): dict(
                rule_G_raw=summaries[str(s)]["test_res"]["rule_G_raw"]["metrics"],
                rule_G_dedup=summaries[str(s)]["test_res"]["rule_G_dedup"]["metrics"],
                rr_1a=summaries[str(s)]["test_res"]["rr_1a_orig_scores"],
            )
            for s in seeds
        },
    )
    if not args.eval_only:
        (res_dir / f"dualscale_{len(seeds)}seeds_report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(f"\n================ SUMMARY ({len(seeds)}-SEED MEAN, 1,347 TEST) ================")
    print(json.dumps({k: report[k] for k in ("n_seeds", "seeds", "trainable_params", "test_mean", "test_std", "test_duration_raw")}, indent=2))


if __name__ == "__main__":
    main()
