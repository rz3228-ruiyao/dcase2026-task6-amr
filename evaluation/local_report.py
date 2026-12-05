"""Score four frozen-slot arms on common local coverage and the full native F1 index."""
import os
import argparse
import json
from pathlib import Path

from metrics import by_qid, score
from val_report import quantized, compute_mr_r1, compute_mr_ap, safe_write


def compare(run, learned, gtfile):
    truth = by_qid(gtfile)
    raw = by_qid(run/"continuous.jsonl")
    frozen = set((learned/"val.txt").read_text(encoding="utf-8-sig").splitlines())
    logs = [json.loads((learned/branch/"manifest.json").read_text()) for branch in ("L1C","L2R")]
    for key in ("train", "val"):
        if logs[0][key] != logs[1][key]:
            raise ValueError(f"Different local {key} inputs")
    if [r["matches_sha256"] for r in logs[0]["epochs"]] != [r["matches_sha256"] for r in logs[1]["epochs"]]:
        raise ValueError("Different GT matching across local arms")
    if not frozen <= set(raw):
        raise ValueError("Frozen local set outside F1")
    results={}
    for grid in ("second","half","continuous"):
        base = {arm:quantized(raw, grid, branch) for arm,branch in (("L0","pre"),("L1O","refined"))}
        for arm in ("L1C","L2R"):
            learned_raw = by_qid(learned/arm/"val_continuous.jsonl")
            if set(learned_raw)!=frozen:
                raise ValueError(f"{arm} coverage")
            base[arm] = quantized(learned_raw, grid, "windows")
        for q in frozen:
            for v in base.values():
                if [r[2] for r in v[q]["pred_relevant_windows"]]!=[r[2] for r in base["L0"][q]["pred_relevant_windows"]]:
                    raise ValueError(f"Score drift: {q}")
                if grid=="second" and v[q]["vid"] != truth[q]["vid"]:
                    raise ValueError(f"Wrong recording: {q}")
        for population in ("common","native_with_fallback"):
            keys = frozen if population=="common" else set(raw)
            arms = {name:{q:rows.get(q,base["L1O"][q]) for q in truth if q in keys} for name,rows in base.items()}
            for name, row in arms.items():
                comparator = {"L0":None,"L1O":"L0","L1C":"L1O","L2R":"L1C"}[name]
                result = score(truth,row,arms.get(comparator),True,arms["L0"])
                pred = list(row.values())
                g = [truth[q] for q in row]
                result["official_ap"] = compute_mr_ap(pred,g,num_workers=0)
                result["official_r1"] = compute_mr_r1(pred,g)
                result["comparator"] = comparator
                result["held_native_refinement_qids"] = sorted(keys-frozen) if name in ("L1C","L2R") else []
                tag=f"{population}_{grid}_{name}"
                safe_write(learned/f"{tag}.json",result)
                if grid=="second":
                    with (learned/f"{tag}_preds.jsonl").open("w",encoding="utf-8") as stream:
                        for v in pred:
                            stream.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+"\n")
                    results[tag]=dict(slices=result["slices"], mAP=result["official_ap"]["average"])
    safe_write(learned/"four_arm_summary.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-f1",type=Path,required=True)
    p.add_argument("--learned",type=Path,required=True)
    p.add_argument("--gt",type=Path,default=Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/manifests/official_35fcbaf/castella_val_release.jsonl"))
    args=p.parse_args()
    compare(args.val_f1,args.learned,args.gt)
