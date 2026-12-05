"""Ideas 1 / 2 vs RR3sem on validation (341), seeds 2023 / 42 / 17 / 7 / 99 / 123 (CPU). Pre-registered 11/29.

Groups present among RR3semin / RR3semlen / RR3seminlen (len groups exist only if the length-prior gate passed).
Per group: first per seed, mean, mAP, short / mid / long, paired difference with RR3sem (per query mean over seeds, summed),
per-seed differences, recording-cluster 95% interval (5,000, seed 62026), verdict 成立 (>= +3, >= 4 seeds up) / 更差 / 没差别.
Reference only: "curve peak" = max over epochs of the 6-seed mean validation first-hits (no per-seed epoch picking).
Output: RUN/analysis/sem2_compare.json
"""
import json

import numpy as np
import torch

from common import RUN, digest, lines

S = (2023, 42, 17, 7, 99, 123)


def per(name):
    return {s: {r["qid"]: (r["vid"], r["first"]) for r in lines(RUN / "runs" / f"{name}_s{s}" / "val_per_query.jsonl")} for s in S}


def peak(name):
    c = np.array([[r["first"] for r in lines(RUN / "runs" / f"{name}_s{s}" / "curve.jsonl")] for s in S]).mean(0)
    return dict(epoch=int(c.argmax()) + 1, value=round(float(c.max()), 1), ep4_12=round(float(c[3:12].mean()), 1))


def paired(A, B):
    qids = sorted(B[S[0]]); vid = {q: B[S[0]][q][0] for q in qids}
    d = {q: np.mean([A[s][q][1] for s in S]) - np.mean([B[s][q][1] for s in S]) for q in qids}
    vids = sorted(set(vid.values())); by = np.array([sum(d[q] for q in qids if vid[q] == v) for v in vids])
    rng = np.random.default_rng(62026); bs = [by[rng.integers(0, len(by), len(by))].sum() for _ in range(5000)]
    seeds = [sum(A[s][q][1] for q in qids) - sum(B[s][q][1] for q in qids) for s in S]
    pos, neg = sum(x > 0 for x in seeds), sum(x < 0 for x in seeds)
    v = "成立" if by.sum() >= 3 and pos >= 4 else "更差" if by.sum() <= -3 and neg >= 4 else "没差别"
    return dict(diff=round(float(by.sum()), 2), ci=np.percentile(bs, [2.5, 97.5]).round(1).tolist(), per_seed=seeds, verdict=v)


def main():
    L = {it["qid"]: max(b - x for x, b in it["windows"]) for it in torch.load(RUN / "inputs" / "pool3_val.pt", weights_only=False)}
    ref = per("RR3sem")
    res = dict(code_sha256=digest(__file__), seeds=S, groups={})
    names = ["RR3sem"] + [n for n in ("RR3semin", "RR3semlen", "RR3seminlen") if (RUN / "runs" / f"{n}_s{S[0]}").exists()]
    for name in names:
        P = per(name)
        sm = [json.loads((RUN / "runs" / f"{name}_s{s}" / "summary.json").read_text(encoding="utf8")) for s in S]
        grp = lambda f: round(float(np.mean([sum(P[s][q][1] for q in P[s] if f(L[q])) for s in S])), 1)
        r = dict(first=[x["val"]["first"] for x in sm], epoch=[x.get("best_epoch") for x in sm],
                 mean=round(float(np.mean([x["val"]["first"] for x in sm])), 2), mAP=round(float(np.mean([x["val"]["mAP"] for x in sm])), 2),
                 short=grp(lambda l: l <= 3), mid=grp(lambda l: 3 < l <= 10), long=grp(lambda l: l > 10), curve_peak=peak(name))
        if name != "RR3sem":
            r["vs_RR3sem"] = paired(P, ref)
        res["groups"][name] = r
        print(name, json.dumps(r, ensure_ascii=False), flush=True)
    (RUN / "analysis" / "sem2_compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
