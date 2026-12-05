"""Single-device P1, G1, G2I, G2R and W2 training. No held-out test reader."""
import argparse
import hashlib
import importlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from detector_io import (CONFIG, config, dataset, detector, digest, hits70, prediction, prepare_batch_inputs,
                         seed_all, start_end_collate, write_json, write_lines)
from controlled import GridDataset, PhysicalDetector, configure_losses


def select(ds, exp, qids, partial, receipts, checked, frozen, stats):
    ids = set(qids.read_text(encoding="utf-8-sig").splitlines()) if qids else None
    if ids and ids - {m["qid"] for m in ds.data}:
        raise ValueError(f"Unknown qid in {qids}")
    selected = []
    population = len(ds.data)
    for m in ds.data:
        if ids is not None and m["qid"] not in ids:
            continue
        root = Path(ds.a_feat_dir)
        files = [root/(m["vid"]+".npz"), Path(ds.q_feat_dir)/("qid"+m["qid"]+".npz")]
        extra = {"G2R":"audio_2hz_odd", "W2":"audio_2s_1hz"}.get(exp)
        if extra:
            files.append(root.parent/extra/(m["vid"]+".npz"))
        available = True
        for f in files:
            if f in checked:
                continue
            receipt = receipts/f.parent.name/(f.stem+".json") if receipts else None
            if not f.exists() or (receipt and not receipt.exists()):
                available = False
                break
            stamp = f.stat()
            identity = [stamp.st_size, stamp.st_mtime_ns]
            previous = frozen.get(str(f))
            sha = previous[2] if previous and previous[:2] == identity else digest(f)
            if receipt and sha != json.loads(receipt.read_text(encoding="utf-8"))["sha256"]:
                raise ValueError(f"Checksum mismatch for {f}")
            checked[f] = sha
            stats[str(f)] = [*identity, sha]
        if available:
            selected.append(m)
        elif not partial:
            raise FileNotFoundError(f"Incomplete {exp} features for {m['qid']}: {files}")
    if not selected or (len(selected) != population and not partial):
        raise ValueError(f"Coverage {len(selected)}/{population}, need complete split or explicit --allow-partial")
    if ids is not None and {m["qid"] for m in selected} != ids:
        raise ValueError(f"Requested common subset has missing features: {qids}")
    ds.data = selected
    return population


def apply_model(model, inputs, metas, targets, exp):
    if exp != "P1":
        inputs["duration"] = inputs["src_aud"].new_tensor([m["duration"] for m in metas])
    return model(**inputs, targets=targets)


def train_item(ds, i, pretrain):
    if not pretrain:
        return ds[i]
    # Native get_span_labels shuffles in place, and the same item then reads its
    # new first window for saliency. Retain that coupling within a call only.
    original = ds.data[i]
    ds.data[i] = dict(original, relevant_windows=list(original["relevant_windows"]))
    try:
        return ds[i]
    finally:
        ds.data[i] = original


@torch.inference_mode()
def evaluate(model, ds, opt, exp, microbatch=None):
    model.eval()
    preds, continuous = [], []
    counts = np.zeros(2, dtype=int)
    # P1 uses native batch-wide coordinates and head masks. Never slice a P1 val batch.
    batch_size = (microbatch or opt.eval_bsz) if exp != "P1" else opt.eval_bsz
    for meta, collated in DataLoader(ds, batch_size=batch_size, collate_fn=start_end_collate):
        inputs, _ = prepare_batch_inputs(collated, opt.device)
        out = apply_model(model, inputs, meta, None, exp)
        scores = out["pred_logits"].softmax(-1)[..., 0].cpu()
        if not (scores.isfinite().all() and out["pred_spans"].isfinite().all()):
            raise ValueError("Nonfinite validation predictions")
        for m, span, s in zip(meta, out["pred_spans"].cpu(), scores):
            order = s.argsort(descending=True, stable=True)
            discrete, raw = prediction(m, span, s, order, 300 if exp == "P1" else m["duration"])
            preds.append(discrete)
            continuous.append(dict(qid=m["qid"], vid=m["vid"], duration=m["duration"],
                                   rank_to_slot=order.tolist(), pred_relevant_windows=raw))
            counts += hits70(discrete, m)
    return counts.tolist(), preds, continuous


def save_atomic(out, name, obj):
    tmp = out / (name + ".part")
    torch.save(obj, tmp)
    os.replace(tmp, out/name)


def save_progress(out, model, optimizer, scheduler, epoch, best, run_key, progress=None):
    save_atomic(out, "last.pth", dict(train_model=model.state_dict(), optimizer=optimizer.state_dict(),
                                      scheduler=scheduler.state_dict(), rng=rng_state(), epoch=epoch,
                                      run_key=run_key, best_hits=best, progress=progress or {}))


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=(n[0], n[1].tolist(), *n[2:]),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)


def restore_rng(s):
    random.setstate(s["python"])
    n = s["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None:
        torch.cuda.set_rng_state(s["cuda"])


def main(a):
    exp = a.exp
    pretrain = exp == "P1"
    if bool(a.parent) == pretrain:
        raise ValueError("P1 starts from scratch; all fine-tunes require --parent P1/best.pth")
    path = a.config or CONFIG/("P200.yml" if pretrain else "B200_fixed.yml")
    opt = config(path, a.device)
    if a.audio_dir:
        opt.a_feat_dir = str(a.audio_dir)
    if a.text_dir:
        opt.t_feat_dir = str(a.text_dir)
    if a.logical_batch:
        opt.bsz = a.logical_batch
    if opt.device == "cuda":
        if not torch.cuda.is_available() or "4080 SUPER" not in torch.cuda.get_device_name():
            raise RuntimeError("Training requires the allocated RTX 4080 SUPER")
        torch.backends.cuda.matmul.allow_tf32 = a.tf32
        torch.backends.cudnn.allow_tf32 = a.tf32
    torch.set_num_threads(a.threads)
    if a.seed is not None:
        opt.seed = a.seed
    epochs = a.epochs or (10 if pretrain else 40)
    logical, micro = opt.bsz, a.microbatch or opt.bsz
    if not (epochs > 0 and 1 <= micro <= logical):
        raise ValueError("epochs and microbatch must be positive, microbatch <= config bsz")
    seed_all(opt.seed)
    verified = {}
    cache_stats = {}
    frozen = {}
    if a.resume and a.out and (a.out/"input_stats.json").is_file():
        frozen = json.loads((a.out/"input_stats.json").read_text(encoding="utf-8"))
    if a.pack:
        if not pretrain or a.train_qids or a.val_qids or a.allow_partial or a.receipts:
            raise ValueError("The verified Clotho pack covers full P1 train and val")
        pack_stats = json.loads((a.pack/"input_stats.json").read_bytes())
    ds, populations = {}, {}
    for split in ("train", "val"):
        base = dataset(opt, split, labels=split == "train")
        if a.pack:
            # The verified bytes used for training are now in the pack. Index the
            # original source hashes without reopening tens of thousands of NPZs.
            populations[split] = len(base)
            for r in base.data:
                for p in (Path(base.a_feat_dir)/(r["vid"]+".npz"),Path(base.q_feat_dir)/("qid"+r["qid"]+".npz")):
                    identity = pack_stats[str(p)]
                    cache_stats[str(p)] = identity
                    verified[p] = identity[2]
        else:
            populations[split] = select(base, exp, getattr(a, split+"_qids"), a.allow_partial, a.receipts,
                                        verified, frozen, cache_stats)
        ds[split] = base if pretrain else GridDataset(base, exp)
        if a.pack:
            import clotho_pack
            clotho_pack.attach(base,a.pack)
        if a.cache:
            from training_speed import enable_cache
            enable_cache(ds[split])
        print(f"{exp} {split}: {len(ds[split])}/{populations[split]}", flush=True)
    builtins = ("D0", "D1", "K1", "R1")
    if a.variant in builtins and exp not in (("P1", "G1") if a.variant == "R1" else ("G1",)):
        raise ValueError("D0/D1/K1 apply to G1; R1 uses P1 then G1")
    native, criterion = detector(opt, a.parent if a.variant != "R1" else None)
    kernel = native.transformer.encoder.uses_official_mamba if a.variant != "R1" else None
    rate = 2 if exp in ("G2I", "G2R") else 1
    model = native if pretrain else PhysicalDetector(native, rate)
    if not pretrain:
        configure_losses(criterion)
    if a.triton and a.variant != "R1":
        from cuda_scan import install
        install(native)
    if a.batched_boundary:
        from training_speed import enable_batched_boundary
        enable_batched_boundary(criterion,rate)
    if a.fast_dn:
        from accelerated_ops import install
        install(native,criterion)
    if a.variant in builtins:
        import variants
        variants.apply_variant(native, a.variant)
        if a.parent and a.variant == "R1":
            native.load_state_dict(torch.load(a.parent, map_location="cpu", weights_only=True)["model"], strict=True)
    elif a.variant:
        # callable(model, criterion, native_config) -> (new_model, new_criterion).
        # Extra variant state is checkpointed alongside the native tensors below.
        module, factory = a.variant.rsplit(":", 1)
        model, criterion = getattr(importlib.import_module(module), factory)(model, criterion, opt)
    model = model.to(opt.device)
    criterion = criterion.to(opt.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=opt.wd)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, opt.lr_drop)
    files = {str(k):v for k,v in sorted(verified.items())}
    key = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
    settings = dict(exp=exp, seed=opt.seed, epochs=epochs, cfg=str(path), config_sha=digest(path),
                    parent_sha=digest(a.parent) if a.parent else None, device=opt.device, variant=a.variant,
                    source=a.source, audio_dir=opt.a_feat_dir, text_dir=opt.t_feat_dir, tf32=a.tf32,
                    logical_batch=logical, microbatch=micro, eval_microbatch=a.eval_microbatch,
                    negative_pairs="rotated within each physical microbatch", counts=populations,
                    split_sha={k:digest(getattr(opt,k+"_path")) for k in ds},
                    qids={k:[m["qid"] for m in v.data] for k,v in ds.items()},
                    features_sha=key(files), torch=str(torch.__version__),
                    native_mamba=kernel,
                    params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    code_sha={f:digest(Path(__file__).with_name(f)) for f in
                              ("train_detector.py","controlled.py","detector_io.py")})
    if a.variant:
        settings["variant_sha"] = digest(variants.__file__ if a.variant in builtins else importlib.import_module(module).__file__)
    if a.triton or a.cache or a.pack or a.batched_boundary:
        settings.update(triton=a.triton, cache=a.cache, pack=str(a.pack), batched_boundary=a.batched_boundary,
                        speed_sha={f:digest(Path(__file__).with_name(f)) for f in
                                   ("cuda_scan.py","training_speed.py","clotho_pack.py")})
    if a.calibration:
        settings["selection_windows"] = [40,200]
    if a.fast_dn or a.bf16:
        settings.update(fast_dn=a.fast_dn,bf16=a.bf16,accelerated_ops_sha=digest(Path(__file__).with_name("accelerated_ops.py")))
    if a.pack:
        if cache_stats != pack_stats:
            raise ValueError("Clotho pack source input identities changed")
        table = json.loads((a.pack/"index.json").read_bytes())
        for k in ("audio","text"):
            if digest(a.pack/(k+".f32")) != table[k+"_sha256"]:
                raise ValueError(f"Corrupt packed {k}")
        settings["pack_index_sha"] = digest(a.pack/"index.json")
    if a.continue_prefix:
        # A pre-validation FP32 prefix can keep the optimizer, shuffle and RNG
        # while upgrading only the checked, Gaussian-draw-preserving arithmetic.
        prior=json.loads((a.continue_prefix/"config.json").read_bytes())
        before={k:v for k,v in prior.items() if k not in ("run_key","native")}
        after=dict(settings)
        after.pop("fast_dn",None)
        after.pop("bf16",None)
        after.pop("accelerated_ops_sha",None)
        before["code_sha"]=dict(before["code_sha"])
        after["code_sha"]=dict(after["code_sha"])
        before["code_sha"].pop("train_detector.py")
        after["code_sha"].pop("train_detector.py")
        if (not pretrain or a.bf16 or not a.fast_dn or before!=after or
            prior["code_sha"]["train_detector.py"]!="afdd8da5312d2a3f26bcec06f0612f18f8d02c236ada70ccab246574d078ced2"):
            raise ValueError("Incompatible prefix configuration")
        settings["prefix_run_key"]=prior["run_key"]
        settings["prefix_checkpoint_sha"]=digest(a.continue_prefix/"last.pth")
    run_key = key(settings)
    out = a.out or CONFIG.parents[1]/"runs"/exp/str(opt.seed)/run_key[:12]
    if not a.resume:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/"config.json", dict(settings, native=vars(opt), run_key=run_key))
        write_json(out/"features.json", files)
        write_json(out/"input_stats.json", cache_stats)
    best, start_epoch, progress, job_updates = -1, 0, {}, 0
    if a.resume or a.continue_prefix:
        checkpoint_dir = out if a.resume else a.continue_prefix
        saved = torch.load(checkpoint_dir/"last.pth", map_location="cpu", weights_only=True)
        expected_key = run_key if a.resume else prior["run_key"]
        if saved["run_key"] != expected_key:
            raise ValueError("Run identity differs from the saved checkpoint")
        if not a.resume and (saved["epoch"]!=0 or saved["best_hits"]!=-1 or not saved["progress"].get("next")):
            raise ValueError("Only a partial first epoch with no validation is eligible")
        model.load_state_dict(saved["train_model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        restore_rng(saved["rng"])
        start_epoch, best = saved["epoch"], saved["best_hits"]
        progress = saved.get("progress", {})
        del saved
    train = ds["train"]
    for epoch in range(start_epoch+1, epochs+1):
        start = time.monotonic()
        model.train()
        criterion.train()
        epoch_loss = progress.get("loss_sum", 0.0)
        skipped_saliency = progress.get("skipped", 0)
        elapsed = progress.get("seconds", 0.0)
        # Use a seeded shuffle per epoch, identical across G arms and recoverable at boundaries.
        generator = torch.Generator().manual_seed(opt.seed + epoch - 1)
        indices = torch.randperm(len(train), generator=generator).tolist()
        for pos in range(progress.get("next", 0), len(indices), logical):
            batch = indices[pos:pos+logical]
            optimizer.zero_grad(set_to_none=True)
            for p in range(0, len(batch), micro):
                ix = batch[p:p+micro]
                meta, data = start_end_collate([train_item(train, i, pretrain) for i in ix])
                inputs, targets = prepare_batch_inputs(data, opt.device)
                with torch.autocast("cuda",torch.bfloat16,enabled=a.bf16):
                    outputs = apply_model(model, inputs, meta, targets, exp)
                if a.bf16:
                    from accelerated_ops import float_outputs
                    outputs=float_outputs(outputs)
                ld = criterion(outputs, targets)
                total = sum(ld[k]*w for k,w in criterion.weight_dict.items() if k in ld)
                if not torch.isfinite(total):
                    raise FloatingPointError(f"Epoch {epoch} sample offset {pos+p}: nonfinite loss")
                (total*(len(ix)/len(batch))).backward()
                epoch_loss += total.detach().item()*len(ix)
                skipped_saliency += int((~targets["saliency_all_labels"].bool().any(1)).sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), opt.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            job_updates += 1
            if job_updates == 1 or job_updates % 50 == 0:
                print(f"{exp} epoch={epoch} items={pos+len(batch)}/{len(indices)} loss={total.detach().item():.4f} "
                      f"device={total.device} slice_s={time.monotonic()-start:.1f}", flush=True)
            stop = a.stop_file and a.stop_file.is_file()
            periodic = a.checkpoint_every and job_updates % a.checkpoint_every == 0
            if (periodic or stop or job_updates == a.updates_per_job) and pos + logical < len(indices):
                progress = dict(next=pos+logical, loss_sum=epoch_loss, skipped=skipped_saliency,
                                seconds=elapsed+time.monotonic()-start)
                save_progress(out, model, optimizer, scheduler, epoch-1, best, run_key, progress)
                write_json(out/"progress.json", dict(completed_epochs=epoch-1, **progress))
                if stop or job_updates == a.updates_per_job:
                    print(f"Checkpointed at epoch {epoch} sample {pos+logical}/{len(indices)}", flush=True)
                    return
        scheduler.step()
        counts, preds, raw = evaluate(model, ds["val"], opt, exp, a.eval_microbatch)
        n = len(preds)
        stats = dict(epoch=epoch, utc=datetime.now(timezone.utc).isoformat(), seconds=elapsed+time.monotonic()-start,
                     train_loss=epoch_loss/len(train), steps=math.ceil(len(train)/logical),
                     pid=os.getpid(), device=str(next(model.parameters()).device),
                     peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if opt.device == "cuda" else None,
                     skipped_saliency=skipped_saliency, n=n, r1_hits=counts[0], oracle10_hits=counts[1],
                     R1_at_07=100*counts[0]/n, Oracle10_at_07=100*counts[1]/n)
        epoch_dir = out/f"epoch_{epoch:03d}"
        epoch_dir.mkdir(exist_ok=True)
        write_lines(epoch_dir/"val_preds.jsonl", preds)
        write_lines(epoch_dir/"continuous.jsonl", raw)
        write_json(epoch_dir/"metrics.json", stats)
        if counts[0] > best:
            best = counts[0]
            payload = dict(model=native.state_dict(), epoch=epoch, hits=best, run_key=run_key)
            if a.variant:
                payload["train_model"] = model.state_dict()
            save_atomic(out, "best.pth", payload)
            if a.calibration and epoch <= 40:
                save_atomic(out, "best_first40.pth", payload)
        if a.calibration and epoch in (40,200):
            checkpoint = "best_first40.pth" if epoch == 40 else "best.pth"
            best_epoch = torch.load(out/checkpoint,map_location="cpu",weights_only=True)["epoch"]
            chosen = out/f"epoch_{best_epoch:03d}"
            write_json(out/f"calibration_{epoch}.json",dict(
                horizon=epoch, current=stats, best_epoch=best_epoch, best_hits=best, n=n,
                qids_sha=key(settings["qids"]["val"]), model=checkpoint, model_sha256=digest(out/checkpoint),
                best_predictions=str(chosen/"val_preds.jsonl"), predictions_sha256=digest(chosen/"val_preds.jsonl"),
                best_continuous=str(chosen/"continuous.jsonl"), current_predictions=str(epoch_dir/"val_preds.jsonl")))
        save_progress(out, model, optimizer, scheduler, epoch, best, run_key)
        write_json(out/"progress.json", dict(completed_epochs=epoch, next=0))
        progress = {}
        print(json.dumps(stats), flush=True)
        if job_updates == a.updates_per_job or (a.stop_file and a.stop_file.is_file()):
            return
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp", choices=["P1","G1","G2I","G2R","W2"], required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--audio-dir", type=Path)
    p.add_argument("--text-dir", type=Path)
    p.add_argument("--source", default="native", help="explicit feature/initialization protocol label")
    p.add_argument("--updates-per-job", type=int, help="save progress and release GPU after N logical updates")
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--parent", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--logical-batch", type=int)
    p.add_argument("--eval-microbatch", type=int, help="controlled validation only")
    p.add_argument("--out", type=Path)
    p.add_argument("--receipts", type=Path)
    p.add_argument("--train-qids", type=Path)
    p.add_argument("--val-qids", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint-every", type=int)
    p.add_argument("--calibration", action="store_true",help="retain the best model at both 40 and 200 epochs")
    p.add_argument("--stop-file", type=Path)
    p.add_argument("--pack", type=Path)
    p.add_argument("--cache", action="store_true")
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fast-dn", action="store_true")
    p.add_argument("--continue-prefix",type=Path)
    p.add_argument("--triton", action="store_true")
    p.add_argument("--batched-boundary", action="store_true")
    p.add_argument("--variant", help="D0, D1, K1, R1 or module:factory(model,criterion,config)")
    main(p.parse_args())
