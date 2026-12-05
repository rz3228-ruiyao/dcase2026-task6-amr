"""All-BiMamba final system RRM and its two-block ablations (CPU). Pre-registered 12/05 (shared notes, "全 BiMamba 最终系统（RRM）+
两块逐项消融"). Validation only (341 queries). Differences are ARM - RRM (negative = removing that piece hurts).
Verdict per arm (12 seeds): diff <= -3 and >= 8 of 12 seeds negative -> "这一项有用"; diff >= +3 and >= 8 positive -> "这一项有害";
otherwise "测不出". Recording-cluster bootstrap 5000, seed 62026 (dmrep.paired).
Every system is scored on its own pool, after exact dedup (first hit unchanged by dedup; asserted against summary.json).
Untrained references on the same 341 queries: KAIST released rules K (orange by p) and G (orange + green, the author's fusion);
score-only (the RRM pool ranked by each detector's own score, dedup); RRM without dedup (top-10 / mAP only).
Descriptive, internal: RRM - RR3krx (the BiGRU version).
Usage: bm_check.py      Output: RUN/analysis/bm.json
"""
import json

import numpy as np
import torch

import bx_check as B
import enc_check as E
from bm_queue import ARMS, P
from common import POOLS, RUN, digest, hit, lines
from dmrep import NEW, OLD, paired, per
from final_dedup import dedup

ALL = OLD + NEW
BLOCK = {"block1_input": ["RRM_noO", "RRM_noG", "RRM_noR", "RRM_noW", "RRM_noRW", "RRM_kmem"],
         "block2_reranker": ["RRM_list", "RRM_notext", "RRM_noset", "RRM_nop", "RRM_nosem", "RRM_inside", "RRM_noxf"]}


def score(preds, items):
    return E.summarize(E.per_query(preds, items)) | dict(mAP=E.official_map(preds, items))


def system(name, prefix):
    items = torch.load(RUN / "inputs" / f"{prefix}_val.pt", weights_only=False)
    ds = []
    for s in ALL:
        sm = score(B.system_preds(f"{name}_s{s}", items), items)
        summ = json.loads((RUN / "runs" / f"{name}_s{s}" / "summary.json").read_text())
        assert sm["first"] == summ["val"]["first"], (name, s)
        ds.append(sm | dict(best_epoch=summ["best_epoch"]))
    cover = sum(any(hit(b, it["windows"]) for b in it["boxes"]) for it in items)
    return B.mean_of(ds) | dict(first_per_seed=[d["first"] for d in ds], epochs=[d["best_epoch"] for d in ds], pool_cover=cover,
                                mean_pool=round(sum(len(it["boxes"]) for it in items) / len(items), 2))


def ranked(items, scores, use_dedup=True):
    preds = []
    for it, s in zip(items, scores):
        d, s = dedup(it, s) if use_dedup else (it, list(s))
        order = sorted(range(len(s)), key=lambda i: -s[i])[:10]
        preds.append(dict(qid=it["qid"], pred_relevant_windows=[[*map(float, d["boxes"][i]), float(s[i])] for i in order]))
    return preds


def kaist_rules(items):
    rows = {r["qid"]: r for r in lines(POOLS["val"])}
    out = {}
    for rule in ("K", "G"):
        preds = []
        for it in items:
            r = rows[it["qid"]]; dec = sorted(r["decoder"])
            box = lambda i: [float(dec[i][1]), float(dec[i][2])] if i < 10 else [float(x) for x in r["green"][i - 10][:2]]
            preds.append(dict(qid=it["qid"], pred_relevant_windows=[[*box(i), float(p)] for i, p in r["ranked"][rule][:10]]))
        out[rule] = {k: v for k, v in score(preds, items).items() if k in ("first", "r1_05", "top10", "mAP", "by_length")}
    return out


def main():
    out = dict(code_sha256=digest(__file__), systems={}, paired={}, references={})
    for name, (prefix, _) in ARMS.items():
        out["systems"][name] = system(name, prefix)
        print(name, out["systems"][name]["first"], out["systems"][name]["mAP"], flush=True)
    base = per("RRM", ALL)
    for block, arms in BLOCK.items():
        out["paired"][block] = {}
        for a in arms:
            p = paired(per(a, ALL), base, ALL, 8)
            pos, neg = sum(x > 0 for x in p["per_seed"]), sum(x < 0 for x in p["per_seed"])
            p["verdict"] = "这一项有用" if p["diff"] <= -3 and neg >= 8 else "这一项有害" if p["diff"] >= 3 and pos >= 8 else "测不出"
            p["halves"] = {h: paired(per(a, ss), per("RRM", ss), ss, 4)["diff"] for h, ss in (("old6", OLD), ("new6", NEW))}
            out["paired"][block][a] = p
    items = torch.load(RUN / "inputs" / f"{P}_val.pt", weights_only=False)
    out["references"]["kaist_rules"] = kaist_rules(items)
    out["references"]["score_only"] = {k: v for k, v in score(ranked(items, [it["score"].tolist() for it in items]), items).items()
                                       if k in ("first", "r1_05", "top10", "mAP", "by_length")}
    nd = []
    for s in ALL:
        v = json.loads((RUN / "runs" / f"RRM_s{s}" / "val_scores.json").read_text(encoding="utf8"))
        sc = dict(zip(v["qids"], v["scores"]))
        nd.append(score(ranked(items, [sc[it["qid"]] for it in items], use_dedup=False), items))
    out["references"]["RRM_no_dedup"] = dict(first=float(np.mean([d["first"] for d in nd])), top10=float(np.mean([d["top10"] for d in nd])),
                                              mAP=round(float(np.mean([d["mAP"] for d in nd])), 3))
    out["internal_RRM_minus_RR3krx"] = paired(base, per("RR3krx", ALL), ALL, 8)
    (RUN / "analysis" / "bm.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf8")
    print(json.dumps(dict(paired=out["paired"], references=out["references"], internal=out["internal_RRM_minus_RR3krx"]),
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
