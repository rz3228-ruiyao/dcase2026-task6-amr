"""Export the released KAIST candidate intervals and frozen audio memory."""
import argparse
import json
import os
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from detector_io import (CONFIG, config, dataset, detector, digest, hits70, prediction,
                         prepare_batch_inputs, seed_all, start_end_collate, write_json, write_lines)

from candidates import candidate_row

def npz_length(path, key):
    with zipfile.ZipFile(path) as z, z.open(key + ".npy") as member:
        version = np.lib.format.read_magic(member)
        read = { (1, 0): np.lib.format.read_array_header_1_0,
                 (2, 0): np.lib.format.read_array_header_2_0 }[version]
        shape, _, dtype = read(member)
    if len(shape) != 2 or shape[0] < 1 or shape[1] != 768 or dtype != np.dtype("float32"):
        raise ValueError(f"Unexpected {path}: {shape}, {dtype}")
    return shape[0]


def inventory(ds, opt, dimensions):
    items, audio, text = [], {}, {}
    hashes = {}
    def read_length(path, key, group):
        if not path.is_file():
            return None
        if opt.receipts:
            receipt = opt.receipts / group / (path.stem + ".json")
            if not receipt.is_file():
                return None
            r = json.loads(receipt.read_text(encoding="utf-8"))
            sha = digest(path)
            if sha != r["sha256"]:
                raise ValueError(f"Feature checksum mismatch: {path}")
            hashes[group + "/" + path.name] = sha
        else:
            hashes[group + "/" + path.name] = digest(path)
        return npz_length(path, key)
    for i, meta in enumerate(ds.data):
        vid, qid = meta["vid"], str(meta["qid"])
        if vid not in audio:
            file = Path(opt.a_feat_dir) / f"{vid}.npz"
            length = read_length(file, "features", "audio_1hz")
            audio[vid] = min(length, opt.max_a_l) if length is not None else None
        file = Path(opt.t_feat_dir) / f"qid{qid}.npz"
        text[qid] = read_length(file, "last_hidden_state", "text")
        ref = dimensions.get(qid, {})
        a, t = audio[vid], text[qid]
        if a is not None and ref.get("audio", a) != a or t is not None and ref.get("text", t) != t:
            raise ValueError(f"Reference shape conflicts with feature header for {qid}")
        items.append(dict(i=i, qid=qid, ready=a is not None and t is not None,
                          audio=a if a is not None else ref.get("audio"),
                          text=t if t is not None else ref.get("text"),
                          duration=float(meta["duration"])))
    return items, hashes


def batch_shape(group, opt):
    # Missing sound lengths are estimated from annotated D only in explicitly partial runs.
    a = max(x["audio"] or min(opt.max_a_l, max(1, int(x["duration"]))) for x in group)
    t = max(x["text"] or 0 for x in group)
    known_a = all(x["audio"] is not None for x in group) or any(x["audio"] == opt.max_a_l for x in group)
    return a, t, known_a, all(x["text"] is not None for x in group)


def pad_inputs(data, audio, text):
    for name, size in (("src_aud", audio), ("src_txt", text)):
        pad = size - data[name].shape[1]
        data[name] = F.pad(data[name], (0, 0, 0, pad))
        data[name + "_mask"] = F.pad(data[name + "_mask"], (0, pad))


def native_head_masks(model, group, indices, offset, audio, text, device):
    """Keep the released T2A .repeat(H,1,1) head layout across compute slices.

    PyTorch flattens (B,H) in sample-major order. In the upstream mask each head
    therefore reads lengths of original row (b*H+h) % B, including omitted rows.
    Only the first (positive-text) pass contributes to prediction or memory.
    """
    b = len(group)
    heads = model.transformer.nhead
    source = (np.array(indices)[:, None] - offset) * heads + np.arange(heads)
    origins = [group[int(i)] for i in (source % b).ravel()]
    ta = torch.tensor([x["audio"] or min(audio, max(1, int(x["duration"]))) for x in origins], device=device)
    tt = torch.tensor([x["text"] or text for x in origins], device=device)
    am = torch.arange(audio, device=device)[None, :] >= ta[:, None]
    tm = torch.arange(text, device=device)[None, :] >= tt[:, None]
    mask = am[:, :, None] & tm[:, None, :]
    def replace(module, args, kwargs):
        kwargs["attn_mask"] = mask
        return args, kwargs
    return [layer.self_attn.register_forward_pre_hook(replace, with_kwargs=True)
            for layer in model.transformer.t2v_encoder.layers]


@torch.inference_mode()
def run(args):
    started = time.monotonic()
    opt = config(args.config, args.device)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    if args.audio_dir:
        opt.a_feat_dir = str(args.audio_dir)
    if args.text_dir:
        opt.t_feat_dir = str(args.text_dir)
    if args.split == "test":
        from detector_io import StartEndDataset
        opt.test_path = str(args.test_manifest)
        ds = StartEndDataset(opt.test_path, opt.a_feat_dir, opt.t_feat_dir, opt.max_q_l,
                             opt.max_a_l, opt.ctx_mode, opt.clip_length, opt.max_windows,
                             opt.span_loss_type, False)
    else:
        ds = dataset(opt, args.split)
    shapes = json.loads(args.shape_map.read_text(encoding="utf-8")) if args.shape_map else {}
    opt.receipts = args.receipts
    entries, feature_hashes = inventory(ds, opt, shapes)
    allowed = set(args.qids.read_text(encoding="utf-8-sig").splitlines()) if args.qids else None
    ids = {x["qid"] for x in entries}
    if len(ids) != len(entries) or (allowed is not None and allowed - ids):
        raise ValueError("Nonunique split qids or unknown requested qids")
    chosen = [x["i"] for x in entries if x["ready"] and (allowed is None or x["qid"] in allowed)]
    print(f"{args.split}: {len(chosen)}/{len(ds)} queries with selected audio and text", flush=True)
    if not chosen or len(chosen) < len(ds) and not args.allow_partial:
        raise SystemExit("Need complete features, or --allow-partial with at least one real pair.")
    chosen = set(chosen)
    out = args.out or Path(opt.results_dir) / (args.split + "_forward")
    if out.exists():
        raise FileExistsError(f"Choose an unused run path: {out}")
    seed_all(opt.seed)
    torch.set_num_threads(args.threads)
    model, _ = detector(opt, args.checkpoint)
    model.eval()
    capture = []
    def before_cascade(module, inputs):
        capture.append(tuple(t.detach().cpu() for t in inputs))
    handle = model.cascade_refine.register_forward_pre_hook(before_cascade)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=out.name + "_", dir=out.parent) as temporary:
        # Rename a child so TemporaryDirectory also works on Windows after publication.
        work = Path(temporary) / "payload"
        (work / "memory").mkdir(parents=True)
        candidates = []
        refined_rows, first_rows, continuous, cache_index, groups = [], [], [], [], []
        totals = np.zeros((2, 2), dtype=int)
        for offset in range(0, len(ds), opt.eval_bsz):
            group = entries[offset:offset + opt.eval_bsz]
            batch = [item["i"] for item in group if item["i"] in chosen]
            if not batch:
                continue
            audio, text, exact_audio, exact_text = batch_shape(group, opt)
            groups.append(dict(first=offset, population=len(group), used=len(batch), audio=audio,
                               text=text, audio_verified=exact_audio, text_verified=exact_text))
            step = args.microbatch or opt.eval_bsz
            for p in range(0, len(batch), step):
                indices = batch[p:p + step]
                meta, collated = start_end_collate([ds[i] for i in indices])
                data, _ = prepare_batch_inputs(collated, args.device)
                pad_inputs(data, audio, text)
                hooks = [] if len(indices) == len(group) else native_head_masks(
                    model, group, indices, offset, audio, text, args.device)
                try:
                    outputs = model(**data)
                finally:
                    for h in hooks:
                        h.remove()
                (hidden, first, memory, mask), = capture
                capture.clear()
                scores = outputs["pred_logits"].softmax(-1)[..., 0].cpu()
                final = outputs["pred_spans"].cpu()
                if not all(t.isfinite().all() for t in (scores, hidden, first, memory, final)):
                    raise ValueError(f"Nonfinite model output in batch starting at {offset}")
                for b, (i, m) in enumerate(zip(indices, meta)):
                    candidates.append(candidate_row(m, outputs, b, released=True))
                    order = scores[b].argsort(descending=True, stable=True)
                    final_row, final_cont = prediction(m, final[b], scores[b], order, 300)
                    first_row, first_cont = prediction(m, first[b], scores[b], order, 300)
                    refined_rows.append(final_row)
                    first_rows.append(first_row)
                    continuous.append(dict(qid=m["qid"], vid=m["vid"], duration=m["duration"],
                                           rank_to_slot=order.tolist(), pre=first_cont, refined=final_cont))
                    if args.split != "test":
                        totals += np.array([hits70(first_row, m), hits70(final_row, m)])
                    path = Path("memory") / f"{i:06d}.npz"
                    np.savez(work / path, slot_id=np.arange(len(order)), rank=order.numpy(),
                             scores=scores[b].numpy(), cw=first[b].numpy(), h=hidden[b].numpy(),
                             memory=memory[b].numpy(), valid=mask[b].numpy(), refined=final[b].numpy(),
                             logits=outputs["pred_logits"][b].cpu().numpy(),
                             centers=np.arange(int(mask[b].sum()), dtype=np.float32) + 0.5)
                    head_indices = [(h + (i-offset)*model.transformer.nhead) % len(group)
                                    for h in range(model.transformer.nhead)]
                    head_lengths_verified = all(group[h]["audio"] is not None and group[h]["text"] is not None
                                                for h in head_indices)
                    cache_index.append(dict(qid=m["qid"], vid=m["vid"], duration=m["duration"],
                                            query=m["query"], file=path.as_posix(), sha256=digest(work / path),
                                            native_batch=offset // opt.eval_bsz, padded_audio=audio, padded_text=text,
                                            head_lengths_verified=head_lengths_verified))
            print(f"batch {offset // opt.eval_bsz}: {len(batch)} queries, padded ({audio},{text})", flush=True)
        handle.remove()
        write_lines(work / (args.split + "_preds.jsonl"), refined_rows)
        write_lines(work / (args.split + "_pre_preds.jsonl"), first_rows)
        write_lines(work / "continuous.jsonl", continuous)
        write_json(work / "candidates.json", candidates)
        write_lines(work / "index.jsonl", cache_index)
        write_json(work / "features.json", feature_hashes)
        n = len(cache_index)
        summary = dict(split=args.split, count=n, population=len(ds), partial=n < len(ds),
                       missing_qids=[x["qid"] for x in entries if x["i"] not in chosen],
                       batches=groups, device=args.device, microbatch=args.microbatch or opt.eval_bsz,
                       complete_native_batches=all(g["used"] == g["population"] for g in groups),
                       checkpoint_sha256=digest(args.checkpoint), config_sha256=digest(args.config),
                       split_sha256=digest(getattr(opt, args.split + "_path")), cache_sha256=digest(work/"index.jsonl"),
                       audio_dir=opt.a_feat_dir, text_dir=opt.t_feat_dir, torch=str(torch.__version__),
                       feature_hashes_sha256=digest(work/"features.json"),
                       missing_lengths_estimated=any(x["audio"] is None or x["text"] is None for x in entries),
                       mamba_official=model.transformer.encoder.uses_official_mamba,
                       utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic()-started)
        summary.update(pid=os.getpid(), model_device=str(next(model.parameters()).device),
                       kernel=type(model.transformer.encoder.layers[0].fwd).__name__,
                       code_sha256=digest(__file__), io_code_sha256=digest(Path(__file__).with_name("detector_io.py")))
        if args.device == "cuda":
            summary.update(gpu=torch.cuda.get_device_name(), tf32=False,
                           max_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        for name, (r1, oracle) in zip(("pre", "refined") if args.split != "test" else (), totals.tolist()):
            summary[name] = dict(r1_hits=r1, oracle_hits=oracle, R1_at_07=100*r1/n, Oracle10_at_07=100*oracle/n)
        write_json(work / "manifest.json", summary)
        work.rename(out)
    print(out, summary.get("refined", "Frozen candidates exported"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG/"kaist.yml")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split", choices=["val", "train", "test"], default="val")
    p.add_argument("--test-manifest", type=Path, help="query metadata for the full development test")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--microbatch", type=int, help="compute slices within original padded batches")
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--qids", type=Path, help="optional UTF-8 list, one selected qid per line")
    p.add_argument("--shape-map", type=Path, help='optional verified JSON {qid: {"audio": T, "text": L}}')
    p.add_argument("--audio-dir", type=Path)
    p.add_argument("--text-dir", type=Path)
    p.add_argument("--receipts", type=Path, help="feature-group receipt root; verify sha256 for each available input")
    args = p.parse_args()
    if args.split == "test" and (not args.test_manifest or args.allow_partial or args.qids):
        p.error("test export requires an explicit full manifest")
    if args.microbatch is not None and args.microbatch < 1:
        p.error("microbatch must be positive")
    run(args)
