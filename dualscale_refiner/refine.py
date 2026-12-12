"""Non-invasive inference plug-in for refining dcase2026-task6-amr candidate pools.

Refines KAIST candidates (source 0 = orange, source 1 = green) using MinimalDualScaleRefiner
while leaving any additional detector candidates (source >= 2, e.g. RM2023) untouched.
"""
from pathlib import Path

import numpy as np
import torch

from .model import SHIFTS, MinimalDualScaleRefiner


def _load_fine_npz(fine_dir, vid, dur, cache):
    if vid not in cache:
        path = Path(fine_dir) / f"{vid}.npz"
        if not path.is_file():
            cache[vid] = None
            return None
        with np.load(path, allow_pickle=False) as z:
            cache[vid] = (
                torch.from_numpy(z["features"].astype(np.float16)),
                torch.from_numpy(z["timestamps_s"].astype(np.float32)),
                torch.from_numpy(z["valid_frames"].astype(np.int16)),
            )
    entry = cache[vid]
    if entry is None:
        return None
    feat, times, vframes = entry
    keep = (times >= 0.0) & (times < dur) & (vframes > 0)
    return feat[keep], times[keep]


@torch.inference_mode()
def refine_pool(items, ckpt_path, txt_map, fine_dir, device="cuda", batch_size=16):
    """Return a shallow-copied list of pool items with refined integer-second `boxes`.

    Args:
        items: list of candidate-pool dicts (matching `memory_w2.0_*.pt` / `frozen_kaist.py` schema),
               each containing `qid`, `vid`, `duration`, `boxes`, `source`.
        ckpt_path: path to `minimal_dualscale_s*.pth`.
        txt_map: dict mapping `qid -> Tensor(L, 256)` (frozen KAIST text projection).
        fine_dir: directory containing `{vid}.npz` 160 ms fine features.
        device: `"cuda"` or `"cpu"`.
        batch_size: inference batch size.

    Returns:
        list[dict]: new item dicts with updated `boxes`; candidates with `source >= 2` or missing
                    160 ms feature files are copied unchanged.
    """
    device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = MinimalDualScaleRefiner().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    model.eval()

    fine_cache = {}
    out = [dict(it, boxes=[list(b) for b in it["boxes"]]) for it in items]

    # Collect indices of items that have valid 160ms features and at least one KAIST (source in {0, 1}) box
    work = []
    for idx, it in enumerate(out):
        src = it["source"].tolist() if torch.is_tensor(it["source"]) else list(it["source"])
        kaist_pos = [j for j, s in enumerate(src) if s in (0, 1)]
        if not kaist_pos or it["qid"] not in txt_map:
            continue
        ft_pair = _load_fine_npz(fine_dir, it["vid"], float(it["duration"]), fine_cache)
        if ft_pair is None or len(ft_pair[0]) == 0:
            continue
        work.append((idx, kaist_pos, ft_pair))

    for start in range(0, len(work), batch_size):
        chunk = work[start:start + batch_size]
        B = len(chunk)
        max_n = max(len(kp) for _, kp, _ in chunk)
        max_lt = max(len(txt_map[out[idx]["qid"]]) for idx, _, _ in chunk)
        max_lf = max(len(ft_pair[0]) for _, _, ft_pair in chunk)

        source = torch.zeros(B, max_n, dtype=torch.long)
        boxes_s = torch.zeros(B, max_n, 2, dtype=torch.float32)
        durations = torch.zeros(B, dtype=torch.float32)
        text_256 = torch.zeros(B, max_lt, 256, dtype=torch.float32)
        text_pad = torch.ones(B, max_lt, dtype=torch.bool)
        fine_audio = torch.zeros(B, max_lf, 768, dtype=torch.float32)
        fine_times = torch.full((B, max_lf), -1.0, dtype=torch.float32)
        fine_pad = torch.ones(B, max_lf, dtype=torch.bool)

        for bi, (idx, kp, (f_i, t_i)) in enumerate(chunk):
            it = out[idx]
            dur = float(it["duration"])
            durations[bi] = dur
            src_all = it["source"].tolist() if torch.is_tensor(it["source"]) else list(it["source"])
            for k, j in enumerate(kp):
                source[bi, k] = int(src_all[j])
                s0 = max(0.0, min(dur, float(it["boxes"][j][0])))
                e0 = max(s0, min(dur, float(it["boxes"][j][1])))
                boxes_s[bi, k, 0] = s0
                boxes_s[bi, k, 1] = e0
            t = txt_map[it["qid"]].float()
            text_256[bi, :len(t)] = t
            text_pad[bi, :len(t)] = False
            fine_audio[bi, :len(f_i)] = f_i.float()
            fine_times[bi, :len(f_i)] = t_i
            fine_pad[bi, :len(f_i)] = False

        with torch.cuda.amp.autocast(enabled=(device == "cuda"), dtype=torch.bfloat16):
            logits, _ = model(
                source.to(device), boxes_s.to(device), durations.to(device),
                text_256.to(device), text_pad.to(device),
                fine_audio.to(device), fine_times.to(device), fine_pad.to(device),
            )
        probs = logits.float().softmax(dim=-1).cpu().numpy()

        for bi, (idx, kp, _) in enumerate(chunk):
            it = out[idx]
            dur = float(it["duration"])
            for k, j in enumerate(kp):
                s0, e0 = float(it["boxes"][j][0]), float(it["boxes"][j][1])
                ds = float(np.dot(probs[bi, k, 0], SHIFTS))
                de = float(np.dot(probs[bi, k, 1], SHIFTS))
                ns = float(np.rint(np.clip(s0 + ds, 0.0, dur)))
                ne = float(np.rint(np.clip(e0 + de, 0.0, dur)))
                if ne < ns:
                    ns, ne = s0, e0
                it["boxes"][j] = [int(round(ns)), int(round(ne))]

    return out
