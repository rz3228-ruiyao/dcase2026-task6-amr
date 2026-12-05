"""Author saliency proposals (green) for all 2,182 development-training queries, CPU replay.

Uses the released KAIST System 3 checkpoint, the full native train archive
(runs/full_version/released/train_native, the same layout as released_train.pt) and the author's
saliency_to_proposals (threshold 0.5, top 10). Continuous seconds are kept, like 绿色候选直接适配/train_green.jsonl.
Check: the archived decoder scores of this archive are reproduced on CPU (max |p| error reported), and the 1,100
queries already in train_green.jsonl are compared after native rounding.
Output: RUN/green_train.jsonl + green_train_seal.json
"""
import os
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK / "runner"))
from evaluate_saliency_fusion import (CONFIG, SOURCE, WEIGHT, config, dataset, detector, digest, discrete,
                                      native_groups, native_head_masks, pad_inputs, prepare_batch_inputs,
                                      proposal_function, start_end_collate, write_json, write_lines)

RUN = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/rerank_v2")
ARCHIVE = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/full_version/released/train_native")
OLD = TASK / "报告/04_IoU质量重排/绿色候选直接适配/train_green.jsonl"


@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    RUN.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ARCHIVE / "manifest.json").read_bytes())
    index = {r["qid"]: r for r in map(json.loads, (ARCHIVE / "index.jsonl").read_text(encoding="utf8").splitlines())}
    opt = config(CONFIG / "O23.yml", "cpu")
    opt.a_feat_dir, opt.t_feat_dir = meta["audio_dir"], meta["text_dir"]
    ds = dataset(opt, "train", labels=False)
    assert len(ds.data) == meta["count"] == 2182
    assert digest(WEIGHT) == meta["checkpoint_sha256"]
    model, _ = detector(opt, WEIGHT)
    model.eval()
    generate = proposal_function()
    records, max_p = {}, 0.
    for first, group, audio, text in native_groups(ds, opt, meta, ARCHIVE):
        indices = [g["i"] for g in group]
        for start in range(0, len(indices), 16):
            part = indices[start:start + 16]
            rows, collated = start_end_collate([ds[i] for i in part])
            inputs, _ = prepare_batch_inputs(collated, "cpu")
            pad_inputs(inputs, audio, text)
            hooks = native_head_masks(model, group, part, first, audio, text, "cpu")
            try:
                out = model(**inputs)
            finally:
                for h in hooks:
                    h.remove()
            p = out["pred_logits"].softmax(-1)[..., 0].numpy()
            for j, m in enumerate(rows):
                qid = m["qid"]
                with np.load(ARCHIVE / index[qid]["file"]) as b:
                    # archive scores are in slot order like p
                    max_p = max(max_p, float(np.abs(p[j][b["slot_id"]] - b["scores"]).max()))
                props = generate(out["saliency_scores"][j], out["audio_mask"][j], m["duration"], threshold=.5, top_k=10)
                assert 1 <= len(props) <= 10 and np.isfinite(props).all()
                records[qid] = dict(qid=qid, vid=m["vid"], duration=m["duration"], green=[[float(v) for v in w] for w in props])
        print(first, len(records), f"max_p_err={max_p:.2e}", flush=True)
    ids = [r["qid"] for r in ds.data]
    assert set(records) == set(ids)
    old = {r["qid"]: r for r in map(json.loads, OLD.read_text(encoding="utf8").splitlines())}
    same = sum([discrete(w[:2]) for w in records[q]["green"]] == [discrete(w[:2]) for w in old[q]["green"]] for q in old)
    out = RUN / "green_train.jsonl"
    write_lines(out, [records[q] for q in ids])
    write_json(RUN / "green_train_seal.json", dict(
        utc=datetime.now(timezone.utc).isoformat(), n=len(ids), proposals=sum(len(r["green"]) for r in records.values()),
        sha256=digest(out), checkpoint=digest(WEIGHT), kaist_code=digest(SOURCE), archive_index=digest(ARCHIVE / "index.jsonl"),
        cpu_vs_archive_max_p_error=max_p, overlap_with_1100=len(old), overlap_identical_after_rounding=same))
    print("done", len(ids), "max_p_err", max_p, "identical on old 1100:", same, "/", len(old))


if __name__ == "__main__":
    main()
