"""Replay both BiMamba checkpoints through the two validation implementations."""
import os
import json
from pathlib import Path

import torch

from detector_io import CONFIG, KAIST, config, dataset, detector, digest, hits70, prediction
from detector_io import prepare_batch_inputs, start_end_collate
from controlled import GridDataset, PhysicalDetector
from o23 import batch_shape, native_head_masks, npz_length, pad_inputs
from standalone_eval.eval import compute_mr_ap

RUN = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs")
ARCHIVE = RUN / "native/O23/2023/v1/val_wav_cuda171"
LOCAL = RUN / "single_session/G1"
REPORT = Path(__file__).resolve().parents[1] / "报告/00_原版验证/BiMamba权重与推理交叉复算.json"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def native_groups(ds, opt, manifest, archive=ARCHIVE):
    # Reconstruct the original batch layout using only files in the historical manifest.
    files = json.loads((archive / "features.json").read_bytes())
    lengths = {}
    for name, checksum in files.items():
        group, filename = name.split("/")
        path = Path(opt.a_feat_dir if group == "audio_1hz" else opt.t_feat_dir) / filename
        assert digest(path) == checksum, path
        lengths[name] = npz_length(path, "features" if group == "audio_1hz" else "last_hidden_state")
    entries = []
    for i, meta in enumerate(ds.data):
        entries.append(dict(i=i, duration=meta["duration"],
                            audio=lengths.get("audio_1hz/" + meta["vid"] + ".npz"),
                            text=lengths.get("text/qid" + meta["qid"] + ".npz")))
    for batch in manifest["batches"]:
        first = batch["first"]
        group = entries[first:first + batch["population"]]
        audio, text, *_ = batch_shape(group, opt)
        assert (audio, text) == (batch["audio"], batch["text"])
        yield first, group, audio, text


def as_hits(row, meta):
    return tuple(int(v) for v in hits70(row, meta))


@torch.inference_mode()
def replay():
    torch.set_num_threads(4)
    torch.manual_seed(2023)
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())
    ids = (RUN / "single_session/castella_matched_v1/val.txt").read_text(encoding="utf-8-sig").splitlines()
    selected = set(ids)
    weights = {"KAIST": KAIST / "checkpoints/system3_seed2023.pth", "G1": LOCAL / "best.pth"}
    result = {"weights_sha256": {key: digest(p) for key, p in weights.items()}, "n": len(ids), "replays": {}}
    marked = {}
    for pipeline, cfg in [("G1", "B200_fixed.yml"), ("KAIST", "O23.yml")]:
        opt = config(CONFIG / cfg, "cpu")
        opt.a_feat_dir, opt.t_feat_dir = manifest["audio_dir"], manifest["text_dir"]
        ds = dataset(opt, "val")
        if pipeline == "KAIST":
            batches = list(native_groups(ds, opt, manifest))
        else:
            ds.data = [m for m in ds.data if m["qid"] in selected]
            ds = GridDataset(ds, "G1")
            batches = [(0, [dict(i=i) for i in range(len(ds))], None, None)]
        models = {}
        for name, path in weights.items():
            model, _ = detector(opt, path)
            models[name] = (PhysicalDetector(model, 1) if pipeline == "G1" else model).eval()
        preds = {name: [] for name in weights}
        gt = []
        for first, group, audio, text in batches:
            indices = [e["i"] for e in group if ds.data[e["i"]]["qid"] in selected]
            for start in range(0, len(indices), 16):
                part = indices[start:start + 16]
                meta, collated = start_end_collate([ds[i] for i in part])
                inputs, _ = prepare_batch_inputs(collated, "cpu")
                gt.extend(meta)
                if pipeline == "KAIST":
                    pad_inputs(inputs, audio, text)
                else:
                    inputs["duration"] = inputs["src_aud"].new_tensor([m["duration"] for m in meta])
                for name, model in models.items():
                    hooks = native_head_masks(model, group, part, first, audio, text, "cpu") if pipeline == "KAIST" else []
                    try:
                        out = model(**inputs)
                    finally:
                        for hook in hooks:
                            hook.remove()
                    scores = out["pred_logits"].softmax(-1)[..., 0]
                    assert scores.isfinite().all() and out["pred_spans"].isfinite().all()
                    for m, span, s in zip(meta, out["pred_spans"], scores):
                        row, _ = prediction(m, span, s, s.argsort(descending=True, stable=True), 300)
                        preds[name].append(row)
        assert len(gt) == len(selected) == len(ids) == 338 and {m["qid"] for m in gt} == selected
        for name, rows in preds.items():
            key = name + "_weights_" + pipeline + "_inference"
            marked[key] = {m["qid"]: as_hits(row, m) for row, m in zip(rows, gt)}
            result["replays"][key] = dict(r1=sum(x[0] for x in marked[key].values()),
                                          oracle=sum(x[1] for x in marked[key].values()),
                                          mAP=compute_mr_ap(rows, gt, num_workers=1)["average"])
            print(key, result["replays"][key], flush=True)
    result["queries"] = {qid: {k: v[qid] for k, v in marked.items()} for qid in ids}
    truth = {m["qid"]: m for m in gt}
    archive_files = {"KAIST": ARCHIVE / "val_preds.jsonl", "G1": LOCAL / "epoch_186/continuous.jsonl"}
    for name, file in archive_files.items():
        expected = {}
        for row in read_rows(file):
            qid = row["qid"]
            if qid not in selected:
                continue
            if name == "G1":
                # Match the four-decimal official export before clipping and rounding.
                coords = torch.tensor([[float(f"{v:.4f}") for v in w[:2]] for w in row["pred_relevant_windows"]])
                row["pred_relevant_windows"] = coords.clamp(0, 300).round().tolist()
            expected[qid] = as_hits(row, truth[qid])
        assert expected == marked[name + "_weights_" + name + "_inference"]
    result["diagonal_per_query_archive_match"] = True
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    replay()
