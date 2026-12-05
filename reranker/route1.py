"""改动 2 Route 1 先导：每秒 7 个 160 ms 细 token 经加权合成一个向量，零初始化后加到该秒的 1 秒音频输入上，再整体送进 KAIST 主干.

Base: released KAIST System 3 (10 slots), same matched protocol as kaist_recipe/slot_capacity.py S10Native
(1,100 train / 338 val queries, local-waveform 1 Hz M2D features, seed 2023, batch 32, FP32, lr 8e-5, native
validation replay). Fine tokens: runs/quick_screen/features/fine_win_mean (single-window, frequency-mean token,
CLAP space), row k = columns whose centre lies in [k, k+1).

Fine branch (no dropout; its parameters are created inside a forked RNG so every arm consumes the same random
numbers as the control):
  v_j   = Wv f_j + pos_j                       j = 1..7 columns of second k
  alpha = softmax_j(q(t) . Wk f_j / sqrt(d))   t = text CLAP embedding (row 0 of the text features); q zero-init,
                                               so the gated arm starts as the uniform arm
  a_k  <- a_k + P(sum_j alpha_j v_j)           P zero-init -> epoch 0 equals the released model exactly
Arms:
  R1U_frz  uniform weights, KAIST frozen, only the branch trains
  R1G_frz  text-gated weights, KAIST frozen
  R1G_ft   text-gated weights, everything trains (compare with S10Native, the same continuation without the branch)
  R1C_ft   control continuation without the branch; with --until 2 it checks that this script reproduces S10Native
Base and branch gradients are clipped separately, so the branch does not change the clipping of KAIST weights.
Pause marker: D:/DCASE2026_Task6/runs/rerank_v2/route1/STOP_REQUESTED (no other STOP file is read).
Usage: route1.py ARM [--until 200] [--seed 2023]   (seed s != 2023 writes to ARM_s{s}; the branch init seed stays 62026)
"""
import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "kaist_recipe"))
sys.path.insert(0, str(TASK / "runner"))
from slot_capacity import CHECKPOINT, VAL_F1, LABELS, NativeValidation, expand, read_rows  # noqa: E402
from remaining_stages import ROOT, COHORT  # noqa: E402
from detector_io import (CONFIG, config, dataset, detector, digest, hits70, prediction,  # noqa: E402
                         prepare_batch_inputs, seed_all, start_end_collate, write_json, write_lines)
from train_detector import select, train_item, save_atomic, rng_state, restore_rng  # noqa: E402
from training_speed import enable_cache, enable_batched_boundary  # noqa: E402
from o23 import native_head_masks  # noqa: E402

OUT = ROOT / "runs/rerank_v2/route1"
STOP = OUT / "STOP_REQUESTED"
FINE = ROOT / "runs/quick_screen/features/fine_win_mean"
ARMS = {"R1U_frz": ("uniform", True), "R1G_frz": ("gated", True), "R1G_ft": ("gated", False), "R1C_ft": (None, False)}
S10 = ROOT / "runs/single_session/S10Native"


class FineBranch(nn.Module):
    def __init__(self, gated, d=256, dim=768):
        super().__init__()
        self.gated, self.d = gated, d
        self.k = nn.Linear(dim, d, bias=False)
        self.q = nn.Linear(dim, d, bias=False)
        nn.init.zeros_(self.q.weight)
        self.v = nn.Linear(dim, d)
        self.pos = nn.Parameter(torch.randn(7, d) * .02)
        self.p = nn.Linear(d, dim)
        nn.init.zeros_(self.p.weight); nn.init.zeros_(self.p.bias)

    def forward(self, fine, mask, text):
        """fine [B,L,7,768], mask [B,L,7] bool, text [B,768] -> residual [B,L,768]"""
        vals = self.v(fine) + self.pos
        if self.gated:
            logits = (self.k(fine) * self.q(text)[:, None, None, :]).sum(-1) / math.sqrt(self.d)
        else:
            logits = torch.zeros(mask.shape, device=fine.device)
        logits = logits.masked_fill(~mask, float("-inf"))
        alpha = torch.nan_to_num(logits.softmax(-1), nan=0.0)          # seconds without columns -> zero
        return self.p((alpha[..., None] * vals).sum(-2)) * mask.any(-1, keepdim=True)


class FineStore:
    def __init__(self, vids):
        self.data = {}
        for vid in sorted(vids):
            path = FINE / f"{vid}.npz"
            if path.exists():
                z = np.load(path)
                self.data[vid] = (torch.from_numpy(z["tokens"]).half(), torch.from_numpy(z["mask"]))

    def batch(self, vids, L, device):
        fine = torch.zeros(len(vids), L, 7, 768, dtype=torch.half)
        mask = torch.zeros(len(vids), L, 7, dtype=torch.bool)
        for i, vid in enumerate(vids):
            if vid in self.data:
                t, m = self.data[vid]
                n = min(L, len(t))
                fine[i, :n], mask[i, :n] = t[:n], m[:n]
        return fine.to(device).float(), mask.to(device)


def attach(model, branch):
    """Add the branch as a submodule and a pre-hook that adds its residual to the audio features."""
    model.fine_branch = branch
    model._fine = None

    def hook(module, args, kwargs):
        if module._fine is None:
            return None
        fine, mask = module._fine
        aud = kwargs["src_aud"]
        res = module.fine_branch(fine, mask, kwargs["src_txt"][:, 0])
        res = torch.cat([res, torch.zeros_like(aud[..., 768:])], -1)       # TEF columns unchanged
        return args, dict(kwargs, src_aud=aud + res * kwargs["src_aud_mask"][..., None])
    return model.register_forward_pre_hook(hook, with_kwargs=True)


class FineValidation(NativeValidation):
    """Same native replay as slot_capacity, with the batch's fine tokens set before each forward."""
    store = None

    @torch.inference_mode()
    def run(self, model, dest, slots, zero=False):
        if self.store is not None:
            # NativeValidation.run iterates self.batches = (meta, inputs, ...); set that batch's fine tokens on the
            # model just before the batch is handed out, i.e. before the forward pre-hook reads them.
            batches, store = self.batches, self.store

            class Tracked(list):
                def __iter__(self_inner):
                    for b in list.__iter__(self_inner):
                        model._fine = store.batch([m["vid"] for m in b[0]], b[1]["src_aud"].shape[1], "cuda")
                        yield b
            self.batches = Tracked(batches)
            try:
                return super().run(model, dest, slots, zero)
            finally:
                self.batches = batches
                model._fine = None
        return super().run(model, dest, slots, zero)


def main(arm, until, seed=2023):
    kind, frozen = ARMS[arm]
    out = OUT / (arm if seed == 2023 else f"{arm}_s{seed}")   # seed 2023 keeps the original folder names
    out.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    assert "4080 SUPER" in torch.cuda.get_device_name()
    opt = config(CONFIG / "B200_fixed.yml", "cuda")
    native_opt = config(CONFIG / "O23.yml", "cuda")
    qids = {s: (COHORT / (s + ".txt")).read_text().splitlines() for s in ("train", "val")}
    train = dataset(opt, "train", labels=True)
    verified = {}
    total = select(train, "G1", COHORT / "train.txt", True, ROOT / "manifests/m2d2025_f32_v1/castella", verified, {}, {})
    assert [m["qid"] for m in train.data] == qids["train"] and len(train) == 1100 and total == 2182
    enable_cache(train)
    with torch.inference_mode():
        val = FineValidation(native_opt, qids["val"])
        evaluator, _ = detector(native_opt, CHECKPOINT)
        evaluator_initial = expand(evaluator, 10)
    model, crit = detector(opt, CHECKPOINT)
    initial = expand(model, 10)
    assert evaluator_initial == initial
    released = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["model"]
    for k, t in model.state_dict().items():
        assert torch.equal(t.cpu(), released[k])
    from cuda_scan import install as use_fast_scan
    from accelerated_ops import install as accelerate
    use_fast_scan(model)
    accelerate(model, crit)
    enable_batched_boundary(crit, 1)
    base_params = list(model.parameters())
    branch_params = []
    if kind:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(62026)
            branch = FineBranch(kind == "gated").cuda()
            twin = FineBranch(kind == "gated").cuda()
        twin.load_state_dict(branch.state_dict())
        attach(model, branch)
        attach(evaluator, twin)
        branch_params = list(branch.parameters())
        store = FineStore({m["vid"] for m in train.data} | {m["vid"] for b in val.batches for m in b[0]})
        val.store = store
        assert all(m["vid"] in store.data for m in train.data), "fine tokens missing for a training recording"
    if frozen:
        for p in base_params:
            p.requires_grad_(False)
    files = {str(k): v for k, v in sorted(verified.items())}
    cfg = dict(arm=arm, branch=kind, frozen_base=frozen, seed=seed, epochs=until, batch=32, precision="FP32", tf32=False,
               parent=str(CHECKPOINT), parent_sha=digest(CHECKPOINT), fine_dir=str(FINE), branch_seed=62026,
               train_config_sha=digest(CONFIG / "B200_fixed.yml"), val_config_sha=digest(CONFIG / "O23.yml"),
               native_validation_receipt=digest(VAL_F1 / "manifest.json"), steps_per_epoch=35,
               train_features_sha=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
               code_sha=digest(__file__), branch_params=sum(p.numel() for p in branch_params),
               control_reference=str(S10))
    if (out / "config.json").is_file() and json.loads((out / "config.json").read_bytes()) != cfg:
        raise ValueError("Route 1 protocol changed for " + arm)
    write_json(out / "config.json", cfg)
    if not (out / "epoch_000/metrics.json").is_file():
        # zero=True asserts that the native replay still gives exactly 108 / 199 with the zero-initialised branch
        write_json(out / "epoch_000/metrics.json", val.run(evaluator, out / "epoch_000", 10, zero=True))
    trainable = branch_params if frozen else base_params + branch_params
    optimizer = torch.optim.AdamW(trainable, lr=opt.lr, weight_decay=opt.wd)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, opt.lr_drop)
    e, pos, best, best_e, elapsed, loss_sum = 1, 0, -1, 0, 0., 0.
    if (out / "last.pth").is_file():
        ck = torch.load(out / "last.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["opt"]); scheduler.load_state_dict(ck["scheduler"])
        restore_rng(ck["rng"])
        e, pos, best, best_e, elapsed, loss_sum = [ck[k] for k in ("epoch", "next", "best", "best_epoch", "seconds", "loss_sum")]

    def save(epoch, next_pos, seconds, loss):
        save_atomic(out, "last.pth", dict(epoch=epoch, next=next_pos, seconds=seconds, loss_sum=loss, best=best,
                    best_epoch=best_e, model=model.state_dict(), opt=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng_state()))
        write_json(out / "progress.json", dict(completed_epochs=epoch - 1, next=next_pos))
    for epoch in range(e, until + 1):
        tic = time.monotonic()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch - 1)).tolist()
        model.train(); crit.train()
        for i in range(pos, len(train), 32):
            ids = order[i:i + 32]
            meta, data = start_end_collate([train_item(train, j, True) for j in ids])
            inputs, targets = prepare_batch_inputs(data, "cuda")
            if kind:
                model._fine = store.batch([m["vid"] for m in meta], inputs["src_aud"].shape[1], "cuda")
            result = model(**inputs, targets=targets)
            loss_dict = crit(result, targets)
            loss = sum(loss_dict[k] * w for k, w in crit.weight_dict.items() if k in loss_dict)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not frozen:
                nn.utils.clip_grad_norm_(base_params, opt.grad_clip, error_if_nonfinite=True)
            if branch_params:
                nn.utils.clip_grad_norm_(branch_params, opt.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
            if STOP.is_file() and i + len(ids) < len(train):
                save(epoch, i + len(ids), elapsed + time.monotonic() - tic, loss_sum)
                return
        scheduler.step()
        with torch.inference_mode():
            evaluator.load_state_dict(model.state_dict())
        folder = out / f"epoch_{epoch:03d}"
        m = val.run(evaluator, folder, 10)
        m.update(epoch=epoch, steps=35, train_loss=loss_sum / len(train), seconds=elapsed + time.monotonic() - tic)
        if kind:
            m["branch_out_norm"] = float(branch.p.weight.norm())
        write_json(folder / "metrics.json", m)
        if m["r1_hits"] > best:
            best, best_e = m["r1_hits"], epoch
            save_atomic(out, "best.pth", dict(epoch=epoch, hits=best, model=model.state_dict()))
        pos, elapsed, loss_sum = 0, 0., 0.
        save(epoch + 1, 0, 0., 0.)
        print(json.dumps(m), flush=True)
        if STOP.is_file():
            return
    write_json(out / "summary.json", dict(best_epoch=best_e, best_hits=best, epochs=until))


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--until", type=int, default=200)
    p.add_argument("--seed", type=int, default=2023)
    a = p.parse_args()
    main(a.arm, a.until, a.seed)
