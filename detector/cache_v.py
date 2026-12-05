"""Replay one selected detector (best.pth = earliest best orange) on train/val/test and cache its orange candidates.

Usage: cache_v.py ARM RUN_DIR
Per split: RUN/cache/ARM_<split>.pt with, per query, slot state h, coarse and final spans, class scores, memory,
centres; plus RUN/cache/ARM_<split>_native.jsonl = the detector's own native 10-slot export.
Validation must reproduce the stored selected-epoch export exactly. Test uses the label-free frozen metadata.
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fv_common import RUN, INPUTS, LABELS, cohort, read, rebase, save
from detector_io import config, detector, prepare_batch_inputs, start_end_collate, prediction, digest, StartEndDataset
from train_detector import apply_model
import controlled

OUT = RUN / "cache"


def build(folder):
    cfg = read(folder / "config.json")
    ck = torch.load(folder / "best.pth", map_location="cpu", weights_only=True)
    opt = config(Path(rebase(cfg["cfg"])), "cuda")
    for k, v in list(vars(opt).items()):
        if isinstance(v, str):
            setattr(opt, k, rebase(v))
    opt.a_feat_dir, opt.t_feat_dir = rebase(cfg["audio_dir"]), rebase(cfg["text_dir"])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    native, _ = detector(opt)
    rate = 2 if cfg["exp"] in ("G2I", "G2R") else 1
    # Same order as the trainer and 全量组合训练/replay.model_for: wrap first, then swap in the R1 (BiGRU) encoder.
    model = controlled.PhysicalDetector(native, rate)
    if cfg["variant"] == "R1":
        from variants import apply_variant
        apply_variant(native, "R1")
    else:
        from cuda_scan import install
        install(native)
    native.load_state_dict(ck["model"])
    return cfg, ck, opt, model.cuda().eval(), rate


def split_dataset(opt, split, cfg):
    path = LABELS / f"castella_{split}_release.jsonl" if split != "test" else INPUTS / "test.jsonl"
    ds = StartEndDataset(str(path), opt.a_feat_dir, opt.t_feat_dir, opt.max_q_l, opt.max_a_l, opt.ctx_mode,
                         opt.clip_length, opt.max_windows, opt.span_loss_type, False)
    keep = cohort(split)
    index = {m["qid"]: m for m in ds.data}
    ds.data = [index[q] for q in keep]
    return controlled.GridDataset(ds, cfg["exp"])


def main(arm, folder):
    folder = Path(folder)
    cfg, ck, opt, model, rate = build(folder)
    seal = {}
    for split in ("train", "val", "test"):
        grid = split_dataset(opt, split, cfg)
        captured, items, exports = [], [], []
        original = controlled.attend_crop

        def observe(layer, h, cw, memory, centers, valid, duration):
            captured.append((h, memory, centers, valid, cw))
            return original(layer, h, cw, memory, centers, valid, duration)
        controlled.attend_crop = observe
        try:
            with torch.inference_mode():
                for metas, data in DataLoader(grid, batch_size=16, collate_fn=start_end_collate):
                    captured.clear()
                    args, _ = prepare_batch_inputs(data, "cuda")
                    out = apply_model(model, args, metas, None, cfg["exp"])
                    h, m, c, v, cw = captured[0]
                    scores = out["pred_logits"].softmax(-1)[..., 0]
                    for i, meta in enumerate(metas):
                        valid = v[i].bool()
                        s = scores[i].float().cpu()
                        final = out["pred_spans"][i].float().cpu()
                        order = s.argsort(descending=True, stable=True)
                        discrete, _ = prediction(meta, final, s, order, meta["duration"])
                        exports.append(discrete)
                        items.append(dict(qid=meta["qid"], vid=meta["vid"], duration=float(meta["duration"]),
                                          windows=meta.get("relevant_windows"), h=h[i].float().cpu(), coarse=cw[i].float().cpu(),
                                          final=final, scores=s, memory=m[i, valid].float().cpu(), centers=c[i, valid].float().cpu()))
        finally:
            controlled.attend_crop = original
        assert [r["qid"] for r in items] == cohort(split)
        jitter = 0
        if split == "val":
            # Boxes and their order must be identical; scores may differ by GPU float jitter at the 4th decimal.
            stored = [json.loads(x) for x in (folder / f"epoch_{ck['epoch']:03d}/val_preds.jsonl").read_text(encoding="utf8").splitlines()]
            for e, s in zip(exports, stored):
                assert e["qid"] == s["qid"] and len(e["pred_relevant_windows"]) == len(s["pred_relevant_windows"]), e["qid"]
                for a, b in zip(e["pred_relevant_windows"], s["pred_relevant_windows"]):
                    assert a[:2] == b[:2] and abs(a[2] - b[2]) <= 2e-4, (e["qid"], a, b)
                    jitter += a[2] != b[2]
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{arm}_{split}.pt"
        torch.save(items, path)
        native = OUT / f"{arm}_{split}_native.jsonl"
        native.write_text("".join(json.dumps(e) + "\n" for e in exports), encoding="utf8")
        seal[split] = dict(file=str(path), sha256=digest(path), native=str(native), native_sha256=digest(native), n=len(items),
                           **({"val_score_jitter_entries": jitter} if split == "val" else {}))
    save(OUT / f"{arm}_seal.json", dict(arm=arm, run=str(folder), epoch=ck["epoch"], hits=ck["hits"], rate=rate,
                                       weight_sha=digest(folder / "best.pth"), splits=seal, val_replay_matches_stored="identical boxes and order; scores within 2e-4"))


if __name__ == "__main__":
    main(*sys.argv[1:])
