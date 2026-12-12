"""Export aggregate CSVs from the local completed studies. Default is a read-only check."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDIES = REPO.parent / "task6_seedcheck"
OUTPUT = REPO / "docs/results"
NAMES = {
    "000": "Raw scores",
    "100": "Gate",
    "010": "Refinement",
    "110": "Gate + refinement",
    "001": "Re-ranking",
    "101": "Gate + re-ranking",
    "011": "Refinement + re-ranking",
    "111": "Gate + refinement + re-ranking",
    "A0": "KAIST original",
    "D1": "KAIST refine in original order",
    "A1": "KAIST re-rank",
    "E1": "KAIST refine keeping learned scores",
    "E2": "KAIST refine and rescore with frozen ranker",
    "E3": "KAIST refine and retrain ranker",
    "B0": "Extra detector alone",
    "B1": "Gated extra detector alone",
}
ABLATIONS = {
    "D2": "Narrow window only",
    "D3": "Wide window only",
    "D4": "No explicit contrasts",
    "D5": "No text attention output",
    "D6": "Repeated 1 Hz features",
    "D7": "Regression only",
    "D8": "Cross-entropy only",
}
METRICS = ("r1_07", "r1_05", "r10_07", "mAP", "short_r1_07", "mean_iou")


def verified(folder):
    root = STUDIES / folder
    receipt = json.loads((root / "COMPLETE.json").read_bytes())
    inputs = {key: (root / f"{key}.json").read_bytes() for key in ("plan", "results")}
    for key, data in inputs.items():
        if hashlib.sha256(data).hexdigest() != receipt[key]:
            raise ValueError(f"Hash mismatch in {folder}/{key}.json")
    result = json.loads(inputs["results"])
    if result["plan"] != receipt["plan"]:
        raise ValueError(f"Wrong plan for {folder}")
    return result


def tables():
    grid = verified("route_grid_v1")
    ref = verified("refiner_v1")
    test = verified("route_devtest_v1")
    metrics = [["split", "queries", "configuration", "runs", *METRICS]]
    contrasts = [["split", "queries", "configuration", "reference", "r1_07_delta_pp",
                  "ci95_lower_pp", "ci95_upper_pp"]]
    validation = {**grid["summary"], **ref["summary"], "A0": ref["summary"]["D0"]}
    for split, n, summary in [
        ("validation", grid["n"], validation),
        ("devtest", test["sizes"]["full"]["n"], test["summary"]["full"]),
        ("devtest_audio", test["sizes"]["common"]["n"], test["summary"]["common"]),
    ]:
        for key, label in {**NAMES, **ABLATIONS}.items():
            if key in summary:
                values = summary[key]
                metrics.append([split, n, label, values["n"], *(values[k] for k in METRICS)])

    comparisons = [
        ("validation", grid["n"], grid["effects"]["all"]),
        ("validation_short", grid["short"], grid["effects"]["short"]),
    ]
    for key, size in test["sizes"].items():
        split = key.replace("full", "devtest").replace("common", "devtest_audio")
        comparisons.append((split, size["n"], test["effects"][key]))
    for split, n, effects in comparisons:
        for pair, changes in effects.items():
            # Two-way and three-way interactions are not simple pairwise differences.
            if pair.count("-") != 1:
                continue
            left, right = pair.split("-")
            value = changes["first"]
            contrasts.append([split, n, NAMES[left], NAMES[right], value["pp"], *value["ci95"]])
    return {"metrics.csv": metrics, "contrasts.csv": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the two aggregate CSVs")
    args = parser.parse_args()
    for name, rows in tables().items():
        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        for row in rows:
            writer.writerow(f"{x:.8f}" if isinstance(x, float) else x for x in row)
        expected = output.getvalue().encode("utf-8")
        path = OUTPUT / name
        if args.write:
            OUTPUT.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)
        elif not path.exists() or path.read_bytes() != expected:
            raise SystemExit(f"{path} differs from the completed studies")
        print(f"{name}: {len(rows) - 1} rows")


if __name__ == "__main__":
    main()
