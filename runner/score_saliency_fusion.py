"""Score the sealed fixed-rule fusion predictions on both CASTELLA splits."""
import sys

import numpy as np

from evaluate_saliency_fusion import ARMS, LABEL, OUT, PROTOCOL, TASK, digest, indexed, read_rows, write_json, write_lines
from standalone_eval.eval import compute_average_precision_detection_wrapper, compute_mr_ap, compute_mr_r1

sys.path.insert(0, str(TASK / "kaist_recipe"))
from whu_evaluate import compare

PAIRS = (("G","K"), ("Q","K"), ("QG","Q"), ("QG","G"), ("QR","Q"), ("QR","G"), ("QG","QR"))


def hit(window, truth):
    a,b = window[:2]
    for c,d in truth:
        intersection = max(0, min(b,d) - max(a,c))
        union = max(b,d) - min(a,c)
        if union > 0 and 10*intersection >= 7*union:
            return True
    return False


def score(split):
    from json import loads
    path = OUT / f"{split}_predictions.jsonl"
    seal = loads((OUT / f"{split}_seal.json").read_bytes())
    assert seal["predictions"] == digest(path) and seal["protocol"] == digest(PROTOCOL)
    records = read_rows(path)
    labels = indexed(LABEL / f"castella_{'test' if split == 'test' else 'val'}_release.jsonl")
    arms = (*ARMS, "green_only")
    details = {arm: [] for arm in arms}
    submissions = {arm: [] for arm in arms}
    ground = []
    diagnostics = []
    for rec in records:
        qid, vid = rec["qid"], rec["vid"]
        gt = labels[qid]
        assert gt["vid"] == vid
        ground.append(gt)
        truth = gt["relevant_windows"]
        xy = {slot: [a,b] for slot,a,b,_,_ in rec["decoder"]}
        xy.update({10+i: w[:2] for i,w in enumerate(rec["green"])})
        good = {k: hit(w,truth) for k,w in xy.items()}
        within_green = [good[10+i] for i in range(len(rec["green"]))]
        diag = dict(qid=qid, vid=vid, green_n=len(within_green), green_any=any(within_green),
                    green_first=bool(within_green and within_green[0]), union_any=any(good.values()), models={})
        gt_ap = [{"video-id":qid, "t-start":a, "t-end":b} for a,b in truth]
        for arm in arms:
            ranking = ([(10+i, w[2]) for i,w in enumerate(rec["green"])]
                       if arm == "green_only" else rec["ranked"][arm])
            slots = [slot for slot,_ in ranking]
            assert 1 <= len(set(slots)) == len(slots) <= 10 and (arm == "green_only" or len(slots) == 10)
            windows = [[*xy[slot],float(f"{value:.4f}")] for slot,value in ranking]
            preds = [{"video-id":qid, "t-start":a, "t-end":b, "score":s} for a,b,s in windows]
            thresholds = np.round(np.arange(.50,.951,.05),2).tolist()
            _, ap = compute_average_precision_detection_wrapper((qid,gt_ap,preds), thresholds)
            m = dict(qid=qid, vid=vid, first=int(good[slots[0]]), oracle=int(any(good[i] for i in slots)),
                     ap=float(np.mean(ap)), winner=slots[0], green_selected=sum(i>=10 for i in slots))
            details[arm].append(m)
            diag["models"][arm] = {k:v for k,v in m.items() if k not in ("qid","vid")}
            submissions[arm].append(dict(qid=qid,vid=vid,pred_relevant_windows=windows))
        diagnostics.append(diag)

    n=len(records)
    totals={}
    for arm in arms:
        preds, rows = submissions[arm], details[arm]
        r1=compute_mr_r1(preds, ground)["0.7"]
        map_=compute_mr_ap(preds,ground,num_workers=1)["average"]
        first=sum(v["first"] for v in rows)
        assert abs(first/n*100-r1)<.0051 and abs(100*np.mean([v["ap"] for v in rows])-map_)<.0051
        totals[arm]=dict(first=first,r1=r1,oracle=sum(v["oracle"] for v in rows),mAP=map_,
                         green_wins=sum(v["winner"]>=10 for v in rows),
                         green_wins_correct=sum(v["first"] for v in rows if v["winner"]>=10),
                         green_extra_kept=sum(v["oracle"] and not b["oracle"] for v,b in zip(rows,details["K"])),
                         decoder_coverage_lost=sum(b["oracle"] and not v["oracle"] for v,b in zip(rows,details["K"])),
                         mean_green_in_ten=float(np.mean([v["green_selected"] for v in rows])))
    if split == "val_nthu":
        assert totals["Q"]["first"] == 137
    else:
        historical=(108,131,199) if split=="val" else (420,451,716)
        assert (totals["K"]["first"],totals["Q"]["first"],totals["K"]["oracle"]) == historical
    assert totals["Q"]["oracle"]==totals["K"]["oracle"]
    pairs={}
    for a,b in (*PAIRS, ("QG","green_only"), ("QR","green_only")):
        pair=compare(details[a],details[b])
        pairs[a+"-"+b] = dict(**pair,gained=len(pair["new"]),lost_count=len(pair["lost"]))
    # Test whether the marginal green benefit changes after enabling Q1.
    def difference(a,b):
        return [dict(qid=x["qid"],vid=x["vid"],**{m:x[m]-y[m] for m in ("first","oracle","ap")})
                for x,y in zip(details[a],details[b])]
    interaction=compare(difference("QG","Q"),difference("G","K"))
    coverage=dict(green_mean=float(np.mean([d["green_n"] for d in diagnostics])),
                  green_any=sum(d["green_any"] for d in diagnostics),green_first=sum(d["green_first"] for d in diagnostics),
                  union=sum(d["union_any"] for d in diagnostics),green_novel=sum(d["green_any"] and not d["models"]["K"]["oracle"] for d in diagnostics),
                  direct_changes_winner_source_vs_original_pool=sum((d["models"]["G"]["winner"]>=10)!=(d["models"]["QG"]["winner"]>=10) for d in diagnostics))
    result=dict(split=split,queries=n,recordings=len({d["vid"] for d in diagnostics}),models=totals,coverage=coverage,
                comparisons=pairs,interaction={m:interaction[m] for m in ("first","oracle","ap")},prediction_sha=seal["predictions"])
    write_lines(OUT / f"{split}_per_query.jsonl", diagnostics)
    write_json(OUT / f"{split}_summary.json",result)
    print(split,totals,coverage,flush=True)
