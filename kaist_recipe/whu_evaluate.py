"""Evaluate identical native slots, fixed-beta selections and post-hoc beta sensitivity."""
import json
from pathlib import Path
import sys
import numpy as np
from remaining_stages import RUN, ROOT, HERE, COHORT
sys.path.insert(0, str(HERE.parent / "evaluation"))
from val_report import by_qid, compute_mr_ap, compute_mr_r1
from standalone_eval.eval import compute_average_precision_detection_wrapper
from metrics import evaluate_query
from record_pair import work_seconds

ARMS = ("Q1Native", "WHUFrozenNative", "Q1HOnlyNative")
OUT = RUN / "diagnostics/WHU_native_comparison"


def output(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def detailed(truth, native, p, expected_oracle=199):
    assert list(p) == list(truth)
    data = []
    for q,gt in truth.items():
        row = p[q]
        def geometry(r):
            return sorted((slot,*w[:2]) for slot,w in zip(r["rank_to_slot"],r["pred_relevant_windows"]))
        assert geometry(row) == geometry(native[q])
        m = evaluate_query(gt,row)
        det = [{"video-id":q,"t-start":a,"t-end":b,"score":s} for a,b,s in row["pred_relevant_windows"]]
        labels = [{"video-id":q,"t-start":a,"t-end":b} for a,b in gt["relevant_windows"]]
        _, ap = compute_average_precision_detection_wrapper((q,labels,det),[round(.5+.05*i,2) for i in range(10)])
        data.append(dict(qid=q,vid=gt["vid"],first=m["r1_07"],oracle=m["oracle10_07"],ap=float(np.mean(ap)),
                         slot=row["rank_to_slot"][0]))
    preds, labels = list(p.values()), list(truth.values())
    official = compute_mr_ap(preds,labels,num_workers=0)
    r1 = compute_mr_r1(preds,labels)
    hit = int(sum(r["first"] for r in data))
    assert abs(100*hit/len(data)-r1["0.7"]) < .00501
    assert abs(100*np.mean([r["ap"] for r in data])-official["average"]) < .00501
    oracle = int(sum(r["oracle"] for r in data))
    if expected_oracle is not None and oracle != expected_oracle:
        raise ValueError(f"Frozen Oracle changed: {oracle} vs {expected_oracle}")
    return data,dict(first=hit,oracle=oracle,r1=r1["0.7"],map=official["average"],official_ap=official,official_r1=r1)


def compare(data, base):
    ids, group = np.unique([r["vid"] for r in data],return_inverse=True)
    draws = np.random.default_rng(62026).integers(len(ids),size=(5000,len(ids)))
    counts = np.bincount(group)[draws].sum(1)
    diffs = {}
    for metric in ("first","oracle","ap"):
        delta = 100*np.array([r[metric]-b[metric] for r,b in zip(data,base)])
        values = np.bincount(group,weights=delta)[draws].sum(1)/counts
        diffs[metric]=dict(delta=float(delta.mean()),ci95=np.percentile(values,[2.5,97.5]).tolist())
    diffs["new"]=[r["qid"] for r,b in zip(data,base) if r["first"]>b["first"]]
    diffs["lost"]=[r["qid"] for r,b in zip(data,base) if r["first"]<b["first"]]
    return diffs


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    truthall=by_qid(ROOT / "manifests/official_35fcbaf/castella_val_release.jsonl")
    truth={q:truthall[q] for q in (COHORT/"val.txt").read_text().splitlines()}
    native=by_qid(RUN/ARMS[0]/"fixed_preds.jsonl")
    disabled, disabled_metrics=detailed(truth,native,native)
    assert disabled_metrics["first"]==108
    cache={}
    summary={"disabled":disabled_metrics,"n":len(truth),"recordings":len({r["vid"] for r in disabled}),"windows":{}}
    for window in (40,200):
        section={}
        details={}
        for beta in (.5,1.5):
            rows={}
            for arm in ARMS:
                folder=RUN/arm
                sel=json.loads((folder/f"calibration_{window}.json").read_bytes())
                path=Path(sel["best_predictions"]) if beta==.5 else folder/f"beta1.5_window{window}.jsonl"
                key=path.read_bytes()
                if key not in cache:
                    cache[key]=detailed(truth,native,by_qid(path))
                data,m=cache[key]
                assert m["first"] == sel["best_hits" if beta==.5 else "sensitivity_hits"]
                rows[arm]=data
                details[arm,str(beta)]=data
                row=dict(**m,epoch=sel["best_epoch"],prediction=str(path),weight=sel["model"],current=sel["current"]["r1_hits"],
                         vs_q1=compare(data,rows[ARMS[0]]),vs_disabled=compare(data,disabled),job_seconds=work_seconds(arm))
                section.setdefault(str(beta),{})[arm]=row
        with (OUT/f"per_query_{window}.jsonl").open("w",encoding="utf8") as f:
            for i,b in enumerate(disabled):
                record=dict(qid=b["qid"],vid=b["vid"],disabled=b,models={arm:{beta:details[arm,beta][i] for beta in ("0.5","1.5")} for arm in ARMS})
                f.write(json.dumps(record)+"\n")
        summary["windows"][str(window)]=section
    output(OUT/"summary.json",summary)
    for w,section in summary["windows"].items():
        for beta,models in section.items():
            for arm,m in models.items():
                print(w,beta,arm,m["epoch"],m["first"],m["oracle"],m["map"],len(m["vs_q1"]["new"]),len(m["vs_q1"]["lost"]),m["vs_q1"]["first"],flush=True)


if __name__=="__main__":
    main()

