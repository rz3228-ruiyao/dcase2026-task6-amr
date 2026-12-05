"""BiMamba vs BiGRU inside the final system (pre-registered 11/30, shared notes "在最终系统上比 BiMamba / BiGRU"). CPU.

Detector level: BiGRU folds B2023f{k} vs BiMamba folds K2023f{k}, k = 0..3 (same folds, seed 2023, same val 341), at the selected
  epoch (cache native export) and at epoch 200; base metrics, distributions and memory statistics as enc_check.py; paired by fold.
  Verdict (hit counts): >= +3 with >= 3 of 4 folds the same way; per-query statistics: 95% cluster interval excludes 0.
System level: RR3bxm (BiGRU fold memory) vs RR3kxm (final system), 12 seeds; first-hit paired comparison (>= +3 with >= 8 of 12
  seeds up); distributions of the final top-1 after exact dedup (scores = sigmoid of the re-ranker logit); agreement; mAP after dedup.
Output: RUN/analysis/bx_compare.json
"""
import json

import numpy as np
import torch

import enc_check as E
from common import RUN, digest, lines
from dmrep import NEW, OLD, paired, per
from final_dedup import dedup

X = RUN / "xfit"
FOLDS = (0, 1, 2, 3)
SEEDS12 = OLD + NEW
STATS = ("iou", "loglen", "dstart", "dend", "score", "div")


def compare(PB, PK, keys, need, label):
    qids = sorted(PK[keys[0]]); vid = {q: PK[keys[0]][q]["vid"] for q in qids}
    res = {}
    for k in ("hit7", "or10", "hit5"):
        d = {q: np.mean([PB[s][q][k] for s in keys]) - np.mean([PK[s][q][k] for s in keys]) for q in qids}
        r = E.cluster_ci(d, vid, True)
        ps = [sum(PB[s][q][k] for q in qids) - sum(PK[s][q][k] for q in qids) for s in keys]
        pos, neg = sum(x > 0 for x in ps), sum(x < 0 for x in ps)
        r.update(per_key=ps, verdict="BiGRU 更好" if r["diff"] >= 3 and pos >= need else "BiMamba 更好" if r["diff"] <= -3 and neg >= need else "没差别")
        res[k] = r
    for k in STATS:
        d = {q: np.mean([PB[s][q][k] for s in keys]) - np.mean([PK[s][q][k] for s in keys]) for q in qids}
        r = E.cluster_ci(d, vid, False)
        r["ks"] = E.ks(np.concatenate([[PB[s][q][k] for q in qids] for s in keys]), np.concatenate([[PK[s][q][k] for q in qids] for s in keys]))
        r["verdict"] = "有区别" if r["ci"][0] > 0 or r["ci"][1] < 0 else "没区别"
        res[k] = r
    res["agreement"] = {}
    for s in keys:
        b, k_ = [PB[s][q]["hit7"] for q in qids], [PK[s][q]["hit7"] for q in qids]
        res["agreement"][s] = dict(both=sum(x and y for x, y in zip(b, k_)), only_bigru=sum(x and not y for x, y in zip(b, k_)),
                                   only_bimamba=sum(y and not x for x, y in zip(b, k_)), neither=sum(not x and not y for x, y in zip(b, k_)))
    print(label, json.dumps({k: (v.get("diff"), v.get("ci"), v.get("verdict")) for k, v in res.items() if isinstance(v, dict) and "diff" in v}, ensure_ascii=False), flush=True)
    return res


def mean_of(ds):
    m = {k: round(float(np.mean([d[k] for d in ds])), 3) for k in ("first", "r1_05", "top10", "mAP", "mean_iou", "diversity")}
    m["by_length"] = {b: round(float(np.mean([d["by_length"][b]["hits"] for d in ds])), 2) for b in ("short", "mid", "long")}
    m["iou_bins"] = np.mean([d["iou_bins"] for d in ds], 0).round(2).tolist()
    for k in ("loglen", "dstart", "dend"):
        m[k] = round(float(np.mean([d[k]["mean"] for d in ds])), 3)
    m["score_auc"] = round(float(np.mean([d["score_auc"] for d in ds])), 3)
    return m


def detector_level(out):
    P = {"selected": {"BiGRU": {}, "BiMamba": {}}, "epoch200": {"BiGRU": {}, "BiMamba": {}}}
    out["detectors"] = {}
    for arm, fam in (("BiGRU", "B2023f"), ("BiMamba", "K2023f")):
        mem = []
        for k in FOLDS:
            name = f"{fam}{k}"
            seal = json.loads((X / "cache" / f"{name}_seal.json").read_text(encoding="utf8"))
            items = torch.load(X / "cache" / f"{name}_val.pt", weights_only=False)
            ms, _ = E.memory_stats(items); mem.append(ms)
            out["detectors"][name] = dict(arm=arm, fold=k, selected_epoch=seal["epoch"], memory=ms)
            for view, path in (("selected", X / "cache" / f"{name}_val_native.jsonl"), ("epoch200", X / name / "epoch_200/val_preds.jsonl")):
                preds = lines(path)
                pq = E.per_query(preds, items); P[view][arm][k] = pq
                out["detectors"][name][view] = E.summarize(pq) | dict(mAP=E.official_map(preds, items))
            assert out["detectors"][name]["selected"]["first"] == seal["hits"], name
            print(name, seal["epoch"], {v: {q: out["detectors"][name][v][q] for q in ("first", "top10", "mAP")} for v in ("selected", "epoch200")}, ms, flush=True)
        out[f"memory_mean_{arm}"] = {q: round(float(np.mean([m[q] for m in mem])), 4) for q in mem[0]}
    for view in P:
        out[f"det_{view}"] = compare(P[view]["BiGRU"], P[view]["BiMamba"], FOLDS, 3, f"det_{view}")
        for arm, fam in (("BiGRU", "B2023f"), ("BiMamba", "K2023f")):
            out[f"det_{view}"][f"mean_{arm}"] = mean_of([out["detectors"][f"{fam}{k}"][view] for k in FOLDS])


def system_preds(run, items):
    v = json.loads((RUN / "runs" / run / "val_scores.json").read_text(encoding="utf8"))
    sc = dict(zip(v["qids"], v["scores"]))
    preds = []
    for it in items:
        d, s = dedup(it, sc[it["qid"]])
        order = sorted(range(len(s)), key=lambda i: -s[i])[:10]
        preds.append(dict(qid=it["qid"], pred_relevant_windows=[[*map(float, d["boxes"][i]), float(1 / (1 + np.exp(-s[i])))] for i in order]))
    return preds


def system_level(out):
    items = torch.load(RUN / "inputs" / "pool3sem_val.pt", weights_only=False)
    Q = {"RR3bxm": {}, "RR3kxm": {}}; out["systems"] = {}
    for arm in Q:
        ds = []
        for s in SEEDS12:
            preds = system_preds(f"{arm}_s{s}", items)
            pq = E.per_query(preds, items); Q[arm][s] = pq
            sm = E.summarize(pq) | dict(mAP=E.official_map(preds, items))
            ref = json.loads((RUN / "runs" / f"{arm}_s{s}" / "summary.json").read_text())["val"]["first"]
            assert sm["first"] == ref, (arm, s)
            ds.append(sm)
        out["systems"][arm] = mean_of(ds) | dict(first_per_seed=[d["first"] for d in ds])
    out["sys_paired_first"] = paired(per("RR3bxm", SEEDS12), per("RR3kxm", SEEDS12), SEEDS12, 8)
    out["sys_dist"] = compare(Q["RR3bxm"], Q["RR3kxm"], SEEDS12, 8, "system")
    for half, ss in (("old6", OLD), ("new6", NEW)):
        out[f"sys_half_{half}"] = paired(per("RR3bxm", ss), per("RR3kxm", ss), ss, 4)


def main():
    out = dict(code_sha256=digest(__file__))
    detector_level(out)
    system_level(out)
    (RUN / "analysis" / "bx_compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf8")
    print(json.dumps(dict(sys_paired_first=out["sys_paired_first"], systems=out["systems"]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
