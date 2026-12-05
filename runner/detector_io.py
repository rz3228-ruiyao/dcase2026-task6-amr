"""Shared KAIST detector I/O. Only training and development-validation splits are exposed."""
import os
import hashlib
import json
import random
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml

KAIST = Path(__file__).resolve().parents[1] / "upstream" / "kaist"
CONFIG = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/manifests/kaist_native_v1")
sys.path.insert(0, str(KAIST / "src"))
from dataset import StartEndDataset, prepare_batch_inputs, start_end_collate
from qd_detr import build_model
from span_utils import span_cxw_to_xx


def rebase(p):
    """Absolute paths under the original root (as stored in configs) mapped onto DCASE_ROOT; identity when it is unset."""
    s = str(p).replace("\\", "/")
    root = os.environ.get("DCASE_ROOT")
    return str(Path(root) / s[len("D:/DCASE2026_Task6"):].lstrip("/")) if root and s.lower().startswith("d:/dcase2026_task6") else p


def config(path, device):
    value = yaml.safe_load(Path(rebase(path)).read_text(encoding="utf-8"))
    value = {k: rebase(v) if isinstance(v, str) else v for k, v in value.items()}
    value["device"] = device
    return Namespace(**value)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dataset(opt, split, labels=False):
    if split not in ("train", "val"):
        raise ValueError(split)
    return StartEndDataset(getattr(opt, split + "_path"), opt.a_feat_dir, opt.t_feat_dir,
                           opt.max_q_l, opt.max_a_l, opt.ctx_mode, opt.clip_length,
                           opt.max_windows, opt.span_loss_type, labels)


def detector(opt, checkpoint=None):
    import mamba_encoder
    if opt.device == "cpu":
        mamba_encoder._HAS_OFFICIAL_MAMBA = False
    model, criterion = build_model(opt)
    if checkpoint:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"], strict=True)
    return model.to(opt.device), criterion.to(opt.device)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_lines(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prediction(meta, cxw, scores, order, limit):
    spans = span_cxw_to_xx(cxw.cpu()) * meta["duration"]
    rows = torch.cat([spans, scores.cpu()[:, None]], dim=1)[order].tolist()
    discrete = [[float(f"{x:.4f}") for x in row] for row in rows]
    rounded = torch.tensor(discrete)[:, :2].clamp(0, limit).round().tolist()
    base = {key: meta[key] for key in ("qid", "vid", "query")}
    return dict(base, pred_relevant_windows=[xy + [r[2]] for xy, r in zip(rounded, discrete)]), rows


def hits70(row, meta):
    def hit(window):
        a, b = window[:2]
        return any(max(0, min(b, d) - max(a, c)) >= 0.7 * (max(b, d) - min(a, c))
                   and max(b, d) > min(a, c) for c, d in meta["relevant_windows"])
    hits = [hit(w) for w in row["pred_relevant_windows"]]
    return int(hits[0]), int(any(hits))
