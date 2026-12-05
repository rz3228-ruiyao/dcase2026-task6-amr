"""Replay official single-seed saliency and evaluate frozen decoder/quality-score fusion."""
import argparse
import ast
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from detector_io import (CONFIG, KAIST, StartEndDataset, config, dataset, detector, digest,
                         prepare_batch_inputs, start_end_collate, write_json, write_lines)
from o23 import native_head_masks, pad_inputs
from replay_bimamba_weights import ARCHIVE, RUN, native_groups, read_rows
from span_utils import span_cxw_to_xx

TASK = Path(__file__).resolve().parents[1]
OUT = TASK / "报告/04_IoU质量重排/显著性提案融合"
PROTOCOL = OUT / "评测协议.md"
WORK = RUN / "single_session"
TEST = WORK / "Q1_devtest_frozen_2023"
LABEL = RUN.parent / "manifests/official_35fcbaf"
SOURCE = KAIST / "src/infer_saliency_reuse.py"
WEIGHT = KAIST / "checkpoints/system3_seed2023.pth"
ARMS = ("K", "G", "Q", "QG", "QR")


def proposal_function():
    # Load the actual standalone upstream function without importing its unused training CLI.
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    fn, = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "saliency_to_proposals"]
    module.body = [fn]
    scope = {"torch": torch}
    exec(compile(module, str(SOURCE), "exec"), scope)
    return scope[fn.name]


def indexed(path):
    rows = read_rows(path)
    result = {r["qid"]: r for r in rows}
    assert len(result) == len(rows)
    return result


def rankings(decoder, green):
    # Each decoder row is [slot, start, end, p, p*sqrt(q)], green rows are [start, end, r].
    original = [(slot, p) for slot, _, _, p, _ in decoder]
    quality = [(slot, s) for slot, _, _, _, s in decoder]
    new = [(10 + i, w[2]) for i, w in enumerate(green)]
    def top(rows):
        return sorted(rows, key=lambda v: -v[1])[:10]
    base, sal, q, direct = top(original), top(original + new), top(quality), top(quality + new)
    ordered_slots = iter(slot for slot, _ in q)
    adjusted = [(next(ordered_slots) if slot < 10 else slot, score) for slot, score in sal]
    return dict(K=base, G=sal, Q=q, QG=direct, QR=adjusted)


def discrete(span):
    values = np.array([float(f"{v:.4f}") for v in span], dtype=np.float32)
    return np.rint(values.clip(0, 300)).astype(int).tolist()


def sources(split):
    if split == "val":
        return ARCHIVE, WORK / "Q1Native/fixed_preds.jsonl", WORK / "Q1Native/epoch_009/val_preds.jsonl"
    if split == "val_nthu":
        archive = ARCHIVE.parent / "nthu_audio_local_text_cuda352"
        return archive, OUT / "val_nthu_baseline.jsonl", OUT / "val_nthu_q1.jsonl"
    return TEST / "native", TEST / "predictions/KAIST.jsonl", TEST / "predictions/Q1Native.jsonl"


@torch.inference_mode()
def prepare_feature_check():
    # Rebuild frozen Q1 on the matched validation IDs using archived NTHU features.
    import sys
    sys.path.insert(0, str(TASK / "kaist_recipe"))
    from independent_quality import slot_features
    from priority_rank import original_head
    archive, baseline, qfile = sources("val_nthu")
    ids = (WORK / "castella_matched_v1/val.txt").read_text(encoding="utf-8-sig").splitlines()
    prior = indexed(archive / "val_preds.jsonl")
    idx = indexed(archive / "index.jsonl")
    spec = json.loads((WORK / "Q1Native/calibration_200.json").read_bytes())
    assert digest(spec["model"]) == spec["model_sha256"] and spec["best_epoch"] == 9
    model = original_head().cpu().eval()
    model.load_state_dict(torch.load(spec["model"], weights_only=True, map_location="cpu")["model"])
    records, zrows, fg = [], [], []
    for qid in ids:
        item = idx[qid]
        file = archive / item["file"]
        assert digest(file) == item["sha256"]
        with np.load(file) as blob:
            _, z, scores = slot_features(blob, item["duration"])
            records.append(dict(**prior[qid],rank_to_slot=blob["rank"].tolist()))
            zrows.append(z)
            fg.append(scores)
    quality = model(torch.from_numpy(np.stack(zrows))).squeeze(-1).sigmoid().numpy()
    calibrated = np.stack(fg) * np.sqrt(quality)
    qrows = []
    for row, scores in zip(records, calibrated):
        order = np.argsort(-scores, kind="stable").tolist()
        boxes = dict(zip(row["rank_to_slot"], row["pred_relevant_windows"]))
        spans = [[*boxes[i][:2], float(scores[i])] for i in order]
        qrows.append(dict(row, rank_to_slot=order, pred_relevant_windows=spans))
    write_lines(baseline, records)
    write_lines(qfile, qrows)


@torch.inference_mode()
def infer(split):
    archive, native_file, q_file = sources(split)
    meta = json.loads((archive / "manifest.json").read_bytes())
    native, qrows = indexed(native_file), indexed(q_file)
    assert list(native) == list(qrows) and len(native) == (1347 if split == "test" else 338)
    if split == "test":
        seal = json.loads((TEST / "predictions/seal.json").read_bytes())
        for f in (native_file, q_file):
            assert digest(f) == seal["relative_hashes"][f.name]
    elif split == "val":
        calibration = json.loads((WORK / "Q1Native/calibration_200.json").read_bytes())
        assert calibration["best_epoch"] == 9 and digest(q_file) == calibration["predictions_sha256"]
    raw = indexed(archive / "continuous.jsonl")
    opt = config(CONFIG / "O23.yml", "cpu")
    opt.a_feat_dir, opt.t_feat_dir = meta["audio_dir"], meta["text_dir"]
    if split != "test":
        ds = dataset(opt, "val", labels=False)
    else:
        ds = StartEndDataset(str(TEST / "test_metadata.jsonl"), opt.a_feat_dir, opt.t_feat_dir,
                             opt.max_q_l, opt.max_a_l, opt.ctx_mode, opt.clip_length, opt.max_windows,
                             opt.span_loss_type, False)
    assert digest(WEIGHT) == meta["checkpoint_sha256"]
    model, _ = detector(opt, WEIGHT)
    model.eval()
    green_fn = proposal_function()
    output = []
    max_score_error, max_span_error, top_changes = 0., 0., 0
    for first, group, audio, text in native_groups(ds, opt, meta, archive):
        available = [g["i"] for g in group if ds.data[g["i"]]["qid"] in native]
        for start in range(0, len(available), 16):
            indices = available[start:start + 16]
            rows, collated = start_end_collate([ds[i] for i in indices])
            inputs, _ = prepare_batch_inputs(collated, "cpu")
            pad_inputs(inputs, audio, text)
            hooks = native_head_masks(model, group, indices, first, audio, text, "cpu")
            try:
                out = model(**inputs)
            finally:
                for hook in hooks:
                    hook.remove()
            p = out["pred_logits"].softmax(-1)[..., 0].numpy()
            xx = span_cxw_to_xx(out["pred_spans"]).numpy()
            assert np.isfinite(p).all() and out["saliency_scores"].isfinite().all()
            for j, m in enumerate(rows):
                qid = m["qid"]
                orig, q1, cont = native[qid], qrows[qid], raw[qid]
                assert m["vid"] == orig["vid"] == q1["vid"] == cont["vid"]
                assert orig["rank_to_slot"] == cont["rank_to_slot"]
                saved = np.asarray(cont["refined"])[np.argsort(cont["rank_to_slot"])]
                max_score_error = max(max_score_error, float(np.abs(p[j] - saved[:, 2]).max()))
                max_span_error = max(max_span_error, float(np.abs(xx[j] * m["duration"] - saved[:, :2]).max()))
                top_changes += int(int(np.argmax(p[j])) != cont["rank_to_slot"][0])
                by_slot = dict(zip(q1["rank_to_slot"], q1["pred_relevant_windows"]))
                decoder = []
                for slot, coords in sorted(zip(orig["rank_to_slot"], orig["pred_relevant_windows"])):
                    assert coords[:2] == by_slot[slot][:2] == discrete(saved[slot, :2])
                    assert coords[2] == float(f"{saved[slot,2]:.4f}")
                    decoder.append([slot, *coords[:2], float(saved[slot, 2]), by_slot[slot][2]])
                props = green_fn(out["saliency_scores"][j], out["audio_mask"][j], m["duration"], threshold=.5, top_k=10)
                green = [[*discrete(w[:2]), w[2]] for w in props]
                order = rankings(decoder, green)
                assert [slot for slot, _ in order["K"]] == orig["rank_to_slot"]
                assert [slot for slot, _ in order["Q"]] == q1["rank_to_slot"]
                output.append(dict(qid=qid, vid=m["vid"], decoder=decoder, green=green, ranked=order))
        print(split, first, len(output), flush=True)
    assert [r["qid"] for r in output] == list(native)
    path = OUT / f"{split}_predictions.jsonl"
    write_lines(path, output)
    write_json(OUT / f"{split}_seal.json", dict(utc=datetime.now(timezone.utc).isoformat(),
               n=len(output), protocol=digest(PROTOCOL), predictions=digest(path), saliency_code=digest(SOURCE),
               decoder_checkpoint=digest(WEIGHT), archive_continuous=digest(archive / "continuous.jsonl"),
               original_predictions=digest(native_file), quality_predictions=digest(q_file),
               cpu_vs_archived_max_p_error=max_score_error, cpu_vs_archived_max_endpoint_seconds=max_span_error,
               cpu_vs_archived_decoder_first_slot_changes=top_changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("infer", "score", "feature_check"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.phase == "infer":
        for split in ("val", "test"):
            infer(split)
    elif args.phase == "feature_check":
        prepare_feature_check()
        infer("val_nthu")
        from score_saliency_fusion import score
        score("val_nthu")
    else:
        from score_saliency_fusion import score
        for split in ("val", "test"):
            score(split)
