"""Route 1 detectors as candidate sources for RRpoint (GPU, inference only).

For each detector at epoch 200 (last.pth of its 200-epoch run):
  G2023 route1/R1G_ft        C2023 single_session/S10Native (the seed-2023 control)
  G42   route1/R1G_ft_s42    C42   route1/R1C_ft_s42
  G17   route1/R1G_ft_s17    C17   route1/R1C_ft_s17
run the detector in eval mode on the Route 1 cohort (train 1,100 in cohort order, batches of 32, all full so no
head-mask replay; val 338 with the native replay batches of route1.FineValidation), capture the encoder memory
before the cascade (same hook as runner/o23.py), and build re-ranker inputs exactly like build.py memory w=2.0:
10 refined decoder slots (source 0, raw p) + this detector's own saliency proposals (author saliency_to_proposals,
threshold 0.5, top 10; source 1), native integer seconds, 4 RoIAlign segments of the memory, text tokens, max-IoU target.
Check: on val, decoder-only first / top-10 hits must equal epoch_200/metrics.json of that run.
Output: RUN/inputs/route1_{TAG}_{train,val}.pt, route1_{TAG}_manifest.json, and RUN/route1_export/{TAG}_{split}.jsonl
(boxes, p, green) for audit. Development-testing is not touched.
Usage: route1_export.py [TAG ...]   (default: all six)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import route1
from route1 import (CHECKPOINT, COHORT, ROOT, FineBranch, FineStore, FineValidation, attach, config, CONFIG, dataset,
                    detector, digest, expand, native_head_masks, prepare_batch_inputs, seed_all, select,
                    start_end_collate, write_json, write_lines)
from detector_io import KAIST
from build import cxw_to_xx, segments
from common import RUN, TEXT, discrete, hit, iou, labels

R1 = ROOT / "runs/rerank_v2/route1"
DETECTORS = {
    "G2023": (R1 / "R1G_ft", "gated"), "C2023": (ROOT / "runs/single_session/S10Native", None),
    "G42": (R1 / "R1G_ft_s42", "gated"), "C42": (R1 / "R1C_ft_s42", None),
    "G17": (R1 / "R1G_ft_s17", "gated"), "C17": (R1 / "R1C_ft_s17", None),
}
W = 2.0
SOURCE = KAIST / "src/infer_saliency_reuse.py"


def proposal_function():
    # Same as runner/evaluate_saliency_fusion.proposal_function (which pulls in standalone_eval -> sklearn, absent in
    # dl_mid): load only the author's saliency_to_proposals from the upstream source.
    import ast
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    fn, = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "saliency_to_proposals"]
    module.body = [fn]
    scope = {"torch": torch}
    exec(compile(module, str(SOURCE), "exec"), scope)
    return scope[fn.name]


def build_model(native_opt, run, kind):
    model, _ = detector(native_opt, CHECKPOINT)
    expand(model, 10)
    if kind:
        attach(model, FineBranch(kind == "gated").cuda())
    ck = torch.load(run / "last.pth", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 201 and ck["next"] == 0, (run, ck["epoch"], ck["next"])   # saved after epoch 200
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def item(meta, dur, refined, p, sal, amask, memory, valid, truth, generate):
    boxes = [discrete(x) for x in cxw_to_xx(refined.numpy()) * dur]
    props = generate(sal, amask, dur, threshold=.5, top_k=10)
    assert 1 <= len(props) <= 10 and np.isfinite(props).all()
    green = [[float(v) for v in g] for g in props]
    cands = [(bx, float(s), 0) for bx, s in zip(boxes, p.tolist())] + [(discrete(g[:2]), g[2], 1) for g in green]
    mem = memory[valid.astype(bool)].astype(np.float32)
    segs, masks = zip(*(segments(mem, bx, dur, W) for bx, _, _ in cands))
    text = np.load(TEXT / f"qid{meta['qid']}.npz")["last_hidden_state"].astype(np.float32)
    windows = truth[meta["qid"]]["relevant_windows"]
    it = dict(qid=meta["qid"], vid=meta["vid"], duration=dur, windows=windows,
              boxes=[bx for bx, _, _ in cands], score=torch.tensor([s for _, s, _ in cands]),
              source=torch.tensor([s for _, _, s in cands]),
              segs=torch.from_numpy(np.stack(segs)).half(), segmask=torch.tensor(masks),
              text=torch.from_numpy(text).half(), iou=torch.tensor([max(iou(bx, g) for g in windows) for bx, _, _ in cands]))
    audit = dict(qid=meta["qid"], vid=meta["vid"], duration=dur, decoder=[[*bx, s] for bx, s in zip(boxes, p.tolist())],
                 green=green)
    return it, audit


@torch.inference_mode()
def forward(model, inputs, fine, capture):
    model._fine = fine
    try:
        out = model(**inputs)
    finally:
        model._fine = None
    (_, _, memory, mask), = capture
    capture.clear()
    return out, memory, mask


def main(tags):
    seed_all(2023)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    assert "4080 SUPER" in torch.cuda.get_device_name()
    native_opt = config(CONFIG / "O23.yml", "cuda")
    qids = {s: (COHORT / (s + ".txt")).read_text().splitlines() for s in ("train", "val")}
    train = dataset(native_opt, "train", labels=False)
    select(train, "G1", COHORT / "train.txt", True, ROOT / "manifests/m2d2025_f32_v1/castella", {}, {}, {})
    assert [m["qid"] for m in train.data] == qids["train"] and len(train) == 1100
    with torch.inference_mode():
        val = FineValidation(native_opt, qids["val"])
    store = FineStore({m["vid"] for m in train.data} | {m["vid"] for b in val.batches for m in b[0]})
    truth = {"train": labels("train"), "val": labels("val")}
    generate = proposal_function()
    (RUN / "route1_export").mkdir(parents=True, exist_ok=True)
    for tag in tags:
        run, kind = DETECTORS[tag]
        model = build_model(native_opt, run, kind)
        capture = []
        handle = model.cascade_refine.register_forward_pre_hook(
            lambda module, inputs: capture.append(tuple(t.detach().cpu() for t in inputs)))
        manifest = dict(tag=tag, run=str(run), branch=kind, checkpoint_sha256=digest(run / "last.pth"), epoch=200, w=W,
                        code_sha256=digest(__file__), route1_code_sha256=digest(route1.__file__), splits={})
        for split in ("train", "val"):
            items, audits = [], []
            if split == "train":
                batches = []
                for i in range(0, len(train), 32):
                    meta, data = start_end_collate([train[j] for j in range(i, min(i + 32, len(train)))])
                    inputs, _ = prepare_batch_inputs(data, "cuda")
                    batches.append((meta, inputs, None))
            else:
                batches = [(meta, inputs, (group, indices, offset, audio, text))
                           for meta, inputs, group, indices, offset, audio, text in val.batches]
            for meta, inputs, native in batches:
                fine = store.batch([m["vid"] for m in meta], inputs["src_aud"].shape[1], "cuda") if kind else None
                hooks = []
                if native and len(native[1]) != len(native[0]):
                    group, indices, offset, audio, text = native
                    hooks = native_head_masks(model, group, indices, offset, audio, text, "cuda")
                try:
                    out, memory, mask = forward(model, inputs, fine, capture)
                finally:
                    for h in hooks:
                        h.remove()
                p = out["pred_logits"].softmax(-1)[..., 0].cpu()
                spans = out["pred_spans"].cpu()
                assert p.shape[1] == 10 and torch.isfinite(p).all() and torch.isfinite(spans).all()
                for b, m in enumerate(meta):
                    if split == "val" and m["qid"] not in val.keep:
                        continue
                    it, audit = item(m, float(m["duration"]), spans[b], p[b], out["saliency_scores"][b].cpu(),
                                     out["audio_mask"][b].cpu(), memory[b].numpy(), mask[b].numpy(), truth[split],
                                     generate)
                    items.append(it); audits.append(audit)
            assert [it["qid"] for it in items] == qids[split] if split == "train" else sorted(it["qid"] for it in items) == sorted(qids[split])
            good = [[hit(bx, it["windows"]) for bx in it["boxes"]] for it in items]
            first = sum(g[int(np.argsort(-it["score"][:10].numpy(), kind="stable")[0])] for g, it in zip(good, items))
            dec10 = sum(any(g[:10]) for g in good)
            info = dict(n=len(items), decoder_first=int(first), decoder_top10=int(dec10),
                        pool_cover=int(sum(any(g) for g in good)), candidates=sum(len(it["boxes"]) for it in items))
            if split == "val":
                ref = json.loads((run / "epoch_200/metrics.json").read_text(encoding="utf8"))
                info.update(reference_r1_hits=ref["r1_hits"], reference_oracle10_hits=ref["oracle10_hits"])
                assert (first, dec10) == (ref["r1_hits"], ref["oracle10_hits"]), (tag, first, dec10, ref)
            path = RUN / "inputs" / f"route1_{tag}_{split}.pt"
            torch.save(items, path)
            write_lines(RUN / "route1_export" / f"{tag}_{split}.jsonl", audits)
            info["sha256"] = digest(path)
            manifest["splits"][split] = info
            print(tag, split, json.dumps(info), flush=True)
        handle.remove()
        write_json(RUN / "inputs" / f"route1_{tag}_manifest.json", manifest)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or list(DETECTORS))
