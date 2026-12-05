"""Evaluate native and common output grids under both CASTELLA development-val releases."""
import os
import argparse
from pathlib import Path
import json
import sys
import numpy as np

from metrics import by_qid, score

KAIST = Path(__file__).resolve().parents[1] / "upstream/kaist"
sys.path.insert(0, str(KAIST / "src"))
from standalone_eval.eval import compute_mr_ap, compute_mr_r1


def quantized(raw, mode, branch):
    out = {}
    for qid, r in raw.items():
        arr = np.asarray(r[branch])
        xy = np.clip(arr[:, :2], 0, r["duration"])
        if mode != "continuous":
            formatted = np.array([[float(f"{v:.4f}") for v in w[:2]] for w in arr], dtype=np.float32)
            step = 1 if mode == "second" else .5
            xy = np.rint(np.clip(formatted, 0, r["duration"]) / step) * step
        scores = [float(f"{v:.4f}") for v in arr[:,2]]
        out[qid] = dict(qid=qid, vid=r["vid"], pred_relevant_windows=np.column_stack((xy,scores)).tolist())
    return out


def safe_write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    raw = by_qid(args.run/"continuous.jsonl")
    grids = {"native": (by_qid(args.run/"val_pre_preds.jsonl"), by_qid(args.run/"val_preds.jsonl"))}
    for mode in ("second", "half", "continuous"):
        grids[mode] = tuple(quantized(raw, mode, branch) for branch in ("pre", "refined"))
    for mode, (pre, post) in grids.items():
        for branch, pred in (("pre", pre), ("refined", post)):
            with (args.out/f"{mode}_{branch}_preds.jsonl").open("w", encoding="utf-8") as file:
                for row in pred.values():
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    for release, path in (("kaist", args.historical), ("corrected", args.corrected)):
        gt = by_qid(path)
        for mode, (pre, post) in grids.items():
            if set(pre) != set(raw) or set(post) != set(raw):
                raise ValueError("Inconsistent F1 populations")
            for branch, pred in (("pre",pre), ("refined",post)):
                report = score(gt, pred, pre if branch == "refined" else None, args.allow_partial)
                truths = [gt[k] for k in pred]
                rows = list(pred.values())
                report["official_ap"] = compute_mr_ap(rows, truths, num_workers=0)
                report["official_r1"] = compute_mr_r1(rows, truths)
                for th, metric in (("0.7","r1_07"), ("0.5","r1_05")):
                    if abs(report["official_r1"][th] - report["slices"]["all"][metric]) > .00501:
                        raise ValueError(f"Official R1 disagrees for {release}/{mode}/{branch}/{th}")
                safe_write(args.out/f"{release}_{mode}_{branch}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--historical", type=Path, default=KAIST/"data/castella_val_release.jsonl")
    p.add_argument("--corrected", type=Path, default=Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/manifests/official_35fcbaf/castella_val_release.jsonl"))
    p.add_argument("--allow-partial", action="store_true")
    main(p.parse_args())
