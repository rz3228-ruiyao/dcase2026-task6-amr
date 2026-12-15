"""Score a candidate export on the matching set of labeled queries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "upstream/kaist/src")]
from standalone_eval.eval import compute_mr_ap
from reranker.common import iou


def rows(path):
    records = [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    index = {r["qid"]: r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate query ID")
    return index


def metrics(predictions, truth):
    if not predictions or not set(predictions) <= set(truth):
        raise ValueError("Predictions are empty or contain unknown query IDs")
    overlap = []
    for q, row in predictions.items():
        windows = row["pred_relevant_windows"]
        if not 1 <= len(windows) <= 10:
            raise ValueError(f"Invalid interval count for {q}")
        overlap.append([max(iou(b,w) for w in truth[q]["relevant_windows"]) for b in windows])
    ap = compute_mr_ap(list(predictions.values()), [truth[q] for q in predictions], num_workers=1)["average"]
    return dict(queries=len(predictions), available_queries=len(truth),
                R1=100*float(np.mean([o[0] >= .7 for o in overlap])),
                R10=100*float(np.mean([max(o) >= .7 for o in overlap])), mAP=ap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--expected", type=int, required=True, help="341 validation or 1347 full development-test queries")
    args = parser.parse_args()
    output = rows(args.predictions)
    if len(output) != args.expected:
        parser.error(f"Expected {args.expected} predictions, got {len(output)}")
    print(json.dumps(metrics(output, rows(args.annotations)), indent=2))
