"""Score ordered KAIST JSONL predictions and paired differences on identical queries."""
import argparse
import json
from pathlib import Path

import numpy as np


def by_qid(path):
    result = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        key = row["qid"]
        if key in result:
            raise ValueError(f"Duplicate qid {key} in {path}")
        result[key] = row
    return result


def evaluate_query(truth, prediction, locked=None):
    gt = np.asarray(truth["relevant_windows"], dtype=float)
    spans = np.asarray(prediction["pred_relevant_windows"], dtype=float)
    if spans.shape not in ((10, 2), (10, 3)) or not np.isfinite(spans).all():
        raise ValueError(f"Expected ten finite intervals for {truth['qid']}")
    if prediction.get("vid", truth["vid"]) != truth["vid"]:
        raise ValueError(f"Recording mismatch for {truth['qid']}")
    if spans.shape[1] == 3 and np.any(np.diff(spans[:, 2]) > 0):
        raise ValueError(f"Unsorted scores for {truth['qid']}")
    pred = spans[:, :2]
    lengths = gt[:, 1] - gt[:, 0]
    widths = pred[:, 1] - pred[:, 0]
    if np.any(widths < 0) or not len(gt) or np.any(lengths <= 0) or not np.isfinite(gt).all():
        raise ValueError(f"Invalid interval for {truth['qid']}")
    intersection = np.maximum(0, np.minimum(pred[:, None, 1], gt[:, 1]) -
                              np.maximum(pred[:, None, 0], gt[:, 0]))
    ious = intersection / (widths[:, None] + lengths - intersection)
    error = pred[0] - gt
    best = int(np.lexsort((np.arange(len(gt)), gt[:, 1], gt[:, 0],
                           np.abs(error).sum(1), -ious[0]))[0])
    fixed = best if locked is None else locked
    top, oracle = ious[0].max(), ious.max()
    return dict(qid=truth["qid"], vid=truth["vid"], gt_index=best, n_gt=len(gt),
                short_1_3=bool(np.all((lengths >= 1) & (lengths <= 3))),
                short_10=bool(np.all(lengths <= 10)), multi=len(gt) > 1,
                one_gt=len(gt)==1, two_three_gt=2<=len(gt)<=3, four_plus_gt=len(gt)>=4,
                r1_05=float(top >= .5), r1_07=float(top >= .7),
                oracle10_05=float(oracle >= .5), oracle10_07=float(oracle >= .7), oracle_iou=float(oracle),
                zero_overlap=float(top == 0), gt_switched=float(best != fixed),
                start_bias=float(error[best, 0]), end_bias=float(error[best, 1]),
                start_mae=float(abs(error[best, 0])), end_mae=float(abs(error[best, 1])),
                locked_start_mae=float(abs(error[fixed, 0])), locked_end_mae=float(abs(error[fixed, 1])))


METRICS = ("r1_05", "r1_07", "oracle10_05", "oracle10_07", "oracle_iou", "zero_overlap", "gt_switched",
           "start_bias", "end_bias", "start_mae", "end_mae", "locked_start_mae", "locked_end_mae")


def summarize(rows, reference=None):
    if not rows:
        return {}
    vids, group = np.unique([r["vid"] for r in rows], return_inverse=True)
    samples = np.random.default_rng(62026).integers(len(vids), size=(5000, len(vids)))
    result = {}
    for name in ("all", "short_1_3", "short_10", "multi", "one_gt", "two_three_gt", "four_plus_gt"):
        use = np.array([name == "all" or r[name] for r in rows])
        section = {"queries": int(use.sum()), "recordings": len(np.unique(group[use])),
                   "gt_intervals": sum(r["n_gt"] for r, selected in zip(rows, use) if selected)}
        result[name] = section
        if not use.any():
            continue
        hits = np.array([r["r1_07"] for r in rows], dtype=bool)[use]
        oracle = np.array([r["oracle10_07"] for r in rows], dtype=bool)[use]
        section.update(top1_hits=int(hits.sum()), lower_rank_only=int((oracle & ~hits).sum()),
                       missed_all=int((~oracle).sum()))
        if reference is not None:
            old = np.array([r["r1_07"] for r in reference], dtype=bool)[use]
            section.update(new_top1_hits=int((hits & ~old).sum()), lost_top1_hits=int((old & ~hits).sum()))
        counts = np.bincount(group[use], minlength=len(vids))[samples].sum(1)
        valid = counts > 0
        for metric in METRICS:
            scale = 100 if metric in ("r1_05", "r1_07", "oracle10_05", "oracle10_07", "zero_overlap", "gt_switched") else 1
            values = scale * np.array([r[metric] for r in rows])[use]
            section[metric] = float(values.mean())
            if metric in ("start_mae", "end_mae"):
                section[metric.replace("mae", "median_abs")] = float(np.median(values))
            if reference is not None:
                diff = values - scale * np.array([r[metric] for r in reference])[use]
                sums = np.bincount(group[use], weights=diff, minlength=len(vids))
                draws = sums[samples].sum(1)[valid] / counts[valid]
                section[metric + "_paired"] = dict(delta=float(diff.mean()),
                                                   ci95=np.percentile(draws, [2.5, 97.5]).tolist())
    return result


def score(gt, predictions, ref=None, allow_partial=False, anchor=None):
    checks = [p for p in (predictions, ref, anchor) if p is not None]
    if any(set(p) - set(gt) for p in checks):
        raise ValueError("Unexpected qids in predictions")
    keys = [k for k in gt if all(k in p for p in checks)]
    if not allow_partial and len(keys) != len(gt):
        raise ValueError("Missing predictions. Use --allow-partial for a coverage-labelled subset.")
    lock_source = anchor if anchor is not None else ref
    locks = {k: evaluate_query(gt[k], lock_source[k])["gt_index"] for k in keys} if lock_source is not None else {}
    baseline = [evaluate_query(gt[k], ref[k], locks.get(k)) for k in keys] if ref is not None else None
    rows = [evaluate_query(gt[k], predictions[k], locks.get(k)) for k in keys]
    lengths = [b-a for k in keys for a,b in gt[k]["relevant_windows"]]
    return dict(expected=len(gt), predicted=len(predictions), paired=len(keys),
                missing=[k for k in gt if k not in predictions],
                missing_reference=[] if ref is None else [k for k in gt if k not in ref],
                missing_anchor=[] if anchor is None else [k for k in gt if k not in anchor],
                covered_gt=len(lengths), gt_1_3=sum(1 <= x <= 3 for x in lengths),
                gt_le10=sum(x <= 10 for x in lengths), slices=summarize(rows, baseline), per_query=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--reference", help="Paired comparator and source of locked top-1 GT")
    p.add_argument("--anchor", help="Override locked-GT source with a shared L0 prediction")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    result = score(by_qid(args.gt), by_qid(args.pred), by_qid(args.reference) if args.reference else None,
                   args.allow_partial, by_qid(args.anchor) if args.anchor else None)
    Path(args.out).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
