"""Full 1,347 dev-test: inference only, with the frozen W/R detectors (best.pth, locked epoch). No training, no reselection.

Usage: fulltest_v.py ARM
Features: overlay tree m2d2025_f32_v1_full1347 (build_overlay.py). Queries whose recording has no WAV get no entry here
(scored later as empty = miss). Pass 1 = the frozen 1,185 cohort with exactly cache_v.py's batching; it must reproduce
RUN/cache/ARM_test.pt and ARM_test_native.jsonl. Pass 2 = the remaining queries. Both passes also keep each query's
green candidates (as green_v.py). Output, official order: RUN/full_test/cache/ARM_test.pt, ARM_test_green.pt,
ARM_test_native.jsonl, ARM_seal.json.
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fv_common import RUN, INPUTS, ROOT, cohort, lines, save
from detector_io import prepare_batch_inputs, start_end_collate, prediction, digest, StartEndDataset
from train_detector import apply_model
import controlled
import joint_fusion
import cache_v

OVER = ROOT / "assets/castella/m2d2025_f32_v1_full1347"
OUT = RUN / "full_test/cache"


def infer(model, cfg, rate, grid, proposal):
    captured, items, greens, exports = [], [], [], []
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
                sal = out["saliency_scores"].float().cpu()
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
                    raw = joint_fusion.green_windows(sal[i], v[i].cpu(), c[i].cpu(), meta["duration"], rate, proposal)
                    greens.append(dict(qid=meta["qid"], green=torch.tensor(raw, dtype=torch.float64).reshape(-1, 3)))
    finally:
        controlled.attend_crop = original
    return items, greens, exports


def main(arm):
    folder = RUN / arm
    cfg, ck, opt, model, rate = cache_v.build(folder)
    opt.a_feat_dir = str(OVER / Path(cfg["audio_dir"]).name)
    proposal = joint_fusion.upstream()
    ds = StartEndDataset(str(INPUTS / "test.jsonl"), opt.a_feat_dir, opt.t_feat_dir, opt.max_q_l, opt.max_a_l, opt.ctx_mode,
                         opt.clip_length, opt.max_windows, opt.span_loss_type, False)
    official = [r["qid"] for r in lines(INPUTS / "test.jsonl")]
    index = {m["qid"]: m for m in ds.data}
    keep = set(cohort("test"))
    have = {v for v in {m["vid"] for m in ds.data}
            if all((OVER / g / f"{v}.npz").is_file() for g in ("audio_1hz", "audio_2hz_odd", "audio_2s_1hz"))}
    first = cohort("test")
    second = [q for q in official if q not in keep and index[q]["vid"] in have]
    missing = [q for q in official if q not in keep and index[q]["vid"] not in have]
    result = {}
    for name, ids in (("cohort", first), ("added", second)):
        ds.data = [index[q] for q in ids]
        result[name] = infer(model, cfg, rate, controlled.GridDataset(ds, cfg["exp"]), proposal)
    # Pass 1 must reproduce the sealed 1,185 cache and native export.
    items, _, exports = result["cohort"]
    sealed = torch.load(RUN / "cache" / f"{arm}_test.pt", weights_only=False)
    span = max(float((a["final"] - b["final"]).abs().max()) for a, b in zip(items, sealed))
    score = max(float((a["scores"] - b["scores"]).abs().max()) for a, b in zip(items, sealed))
    stored = lines(RUN / "cache" / f"{arm}_test_native.jsonl")
    assert [r["qid"] for r in items] == [r["qid"] for r in sealed] == [r["qid"] for r in stored]
    native_same = all(e["pred_relevant_windows"] == s["pred_relevant_windows"] for e, s in zip(exports, stored))
    assert native_same and span <= 1e-4 and score <= 2e-4, (span, score, native_same)
    # Official order over every query that has features.
    merged = {}
    for name in ("cohort", "added"):
        for it, gr, ex in zip(*result[name]):
            merged[it["qid"]] = (it, gr, ex)
    order = [q for q in official if q in merged]
    OUT.mkdir(parents=True, exist_ok=True)
    paths = dict(items=OUT / f"{arm}_test.pt", green=OUT / f"{arm}_test_green.pt", native=OUT / f"{arm}_test_native.jsonl")
    torch.save([merged[q][0] for q in order], paths["items"])
    torch.save([merged[q][1] for q in order], paths["green"])
    paths["native"].write_text("".join(json.dumps(merged[q][2]) + "\n" for q in order), encoding="utf8")
    save(OUT / f"{arm}_seal.json", dict(arm=arm, run=str(folder), epoch=ck["epoch"], weight_sha=digest(folder / "best.pth"),
                                       features=str(opt.a_feat_dir), n_inferred=len(order), n_cohort=len(first),
                                       n_added=len(second), missing_no_wav=missing,
                                       cohort_reproduces_sealed=dict(native_identical=native_same, max_span_diff=span,
                                                                     max_score_diff=score),
                                       **{k: dict(file=str(p), sha256=digest(p)) for k, p in paths.items()}))
    print(json.dumps(dict(arm=arm, inferred=len(order), added=len(second), missing=len(missing), span=span, score=score)))


if __name__ == "__main__":
    main(sys.argv[1])
