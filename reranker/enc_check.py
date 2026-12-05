"""BiMamba (K{seed}) vs BiGRU (B{seed}) on validation (341), seeds 2023 / 42 / 17. Pre-registered 11/29 (shared notes). CPU.

Per detector, at its selected epoch (xfit/cache/{name}_val_native.jsonl, replay-checked by cache_v) and at epoch 200
(xfit/{name}/epoch_200/val_preds.jsonl):
  base   first-hit R1@0.7, R1@0.5, oracle-10 @0.7, official mAP, top-1 IoU
  dist   top-1 IoU bins; log(pred length / GT length); signed start / end error (s) vs the best-matching GT window;
         hits by GT length (longest window <= 3 s / 3-10 s / > 10 s); top-1 score calibration and AUC (hit vs miss);
         mean pairwise IoU among the top 10 (diversity)
  memory (selected epoch only, from the cache): mean cosine of adjacent seconds; inside / outside separation
         (1 - cosine of mean inside-GT vs mean outside vector, queries with both); effective rank (participation ratio)
Paired: BiGRU - BiMamba, per query seed-averaged, 95% interval from 5,000 recording-cluster resamples (seed 62026).
Verdicts: first / top-10 (count of hits): >= +3 with >= 2 of 3 seeds the same way; per-query statistics: interval excludes 0.
Output: RUN/analysis/enc_compare.json
"""
import json
import sys

import numpy as np
import torch

from common import RUN, TASK, digest, hit, iou, lines

X = RUN / "xfit"
SEEDS = (2023, 42, 17)
ARMS = {"BiMamba": "K", "BiGRU": "B"}
BINS = [0, .3, .5, .7, .9, 1.01]


def official_map(preds, items):
    sys.path.insert(0, str(TASK / "upstream/kaist/src"))
    from standalone_eval.eval import compute_mr_ap
    gts = [dict(qid=it["qid"], relevant_windows=it["windows"]) for it in items]
    return compute_mr_ap([dict(qid=p["qid"], pred_relevant_windows=p["pred_relevant_windows"]) for p in preds], gts, num_workers=1)["average"]


def per_query(preds, items):
    out = {}
    for p, it in zip(preds, items):
        assert p["qid"] == it["qid"]
        w = p["pred_relevant_windows"]; gt = it["windows"]; top = w[0]
        ious = [iou(top, g) for g in gt]; g = gt[int(np.argmax(ious))]
        L = max(b - a for a, b in gt)
        pl, gl = max(top[1] - top[0], 1e-3), max(g[1] - g[0], 1e-3)
        pair = [iou(a, b) for i, a in enumerate(w[:10]) for b in w[i + 1:10]]
        out[it["qid"]] = dict(vid=it["vid"], hit7=int(hit(top, gt)), hit5=int(max(ious) >= .5), or10=int(any(hit(b, gt) for b in w[:10])),
                              iou=max(ious), loglen=float(np.log(pl / gl)), dstart=top[0] - g[0], dend=top[1] - g[1],
                              score=top[2], div=float(np.mean(pair)) if pair else 0., gtlen=L)
    return out


def auc(pos, neg):
    if not pos or not neg:
        return None
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean()))


def memory_stats(items):
    adj, sep, allv = [], [], []
    for it in items:
        m = it["memory"].numpy(); c = it["centers"].numpy()
        n = np.linalg.norm(m, axis=1, keepdims=True) + 1e-8; u = m / n
        if len(u) > 1:
            adj.append(float((u[1:] * u[:-1]).sum(1).mean()))
        inside = np.zeros(len(c), bool)
        for a, b in it["windows"]:
            inside |= (c >= a) & (c <= b)
        if inside.any() and (~inside).any():
            mi, mo = m[inside].mean(0), m[~inside].mean(0)
            sep.append(float(1 - mi @ mo / (np.linalg.norm(mi) * np.linalg.norm(mo) + 1e-8)))
        allv.append(m)
    v = np.concatenate(allv); v = v - v.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(v, rowvar=False)), 0, None)
    return dict(adjacent_cos=round(float(np.mean(adj)), 4), inside_outside_sep=round(float(np.mean(sep)), 4),
                effective_rank=round(float(ev.sum() ** 2 / (ev ** 2).sum()), 1)), dict(adj=adj, sep=sep)


def summarize(P):
    vals = list(P.values())
    a = lambda k: np.array([v[k] for v in vals], float)
    q = lambda x: np.percentile(x, [10, 25, 50, 75, 90]).round(2).tolist()
    hits = [v["score"] for v in vals if v["hit7"]]; miss = [v["score"] for v in vals if not v["hit7"]]
    sc = a("score"); h = a("hit7")
    calib = {f"{lo}-{hi}": dict(n=int(((sc >= lo) & (sc < hi)).sum()), hit_rate=round(float(h[(sc >= lo) & (sc < hi)].mean()), 3) if ((sc >= lo) & (sc < hi)).any() else None)
             for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01))}
    L = a("gtlen")
    return dict(first=int(h.sum()), r1_05=int(a("hit5").sum()), top10=int(a("or10").sum()), mean_iou=round(float(a("iou").mean()), 4),
                iou_bins=np.histogram(a("iou"), BINS)[0].tolist(),
                loglen=dict(mean=round(float(a("loglen").mean()), 3), q=q(a("loglen"))),
                dstart=dict(mean=round(float(a("dstart").mean()), 2), q=q(a("dstart")), within1s=round(float((np.abs(a("dstart")) <= 1).mean()), 3)),
                dend=dict(mean=round(float(a("dend").mean()), 2), q=q(a("dend")), within1s=round(float((np.abs(a("dend")) <= 1).mean()), 3)),
                by_length={k: dict(n=int(m.sum()), hits=int(h[m].sum())) for k, m in (("short", L <= 3), ("mid", (L > 3) & (L <= 10)), ("long", L > 10))},
                score_auc=auc(hits, miss), calibration=calib, diversity=round(float(a("div").mean()), 4))


def ks(x, y):
    x, y = np.sort(x), np.sort(y); z = np.concatenate([x, y])
    return round(float(np.max(np.abs(np.searchsorted(x, z, "right") / len(x) - np.searchsorted(y, z, "right") / len(y)))), 3)


def cluster_ci(d, vid, total):
    vids = sorted(set(vid.values())); keys = list(d)
    by = np.array([sum(d[q] for q in keys if vid[q] == v) for v in vids]); cnt = np.array([sum(1 for q in keys if vid[q] == v) for v in vids])
    rng = np.random.default_rng(62026); bs = []
    for _ in range(5000):
        i = rng.integers(0, len(vids), len(vids)); bs.append(by[i].sum() if total else by[i].sum() / cnt[i].sum())
    est = by.sum() if total else by.sum() / cnt.sum()
    return dict(diff=round(float(est), 4 if not total else 2), ci=np.percentile(bs, [2.5, 97.5]).round(4 if not total else 1).tolist())


def compare(PB, PK, label):
    qids = sorted(PK[SEEDS[0]]); vid = {q: PK[SEEDS[0]][q]["vid"] for q in qids}
    res = {}
    for k in ("hit7", "or10", "hit5"):
        d = {q: np.mean([PB[s][q][k] for s in SEEDS]) - np.mean([PK[s][q][k] for s in SEEDS]) for q in qids}
        r = cluster_ci(d, vid, True)
        ps = [sum(PB[s][q][k] for q in qids) - sum(PK[s][q][k] for q in qids) for s in SEEDS]
        pos, neg = sum(x > 0 for x in ps), sum(x < 0 for x in ps)
        r.update(per_seed=ps, verdict="BiGRU 更好" if r["diff"] >= 3 and pos >= 2 else "BiMamba 更好" if r["diff"] <= -3 and neg >= 2 else "没差别")
        res[k] = r
    for k in ("iou", "loglen", "dstart", "dend", "score", "div"):
        d = {q: np.mean([PB[s][q][k] for s in SEEDS]) - np.mean([PK[s][q][k] for s in SEEDS]) for q in qids}
        r = cluster_ci(d, vid, False)
        r["ks"] = ks(np.concatenate([[PB[s][q][k] for q in qids] for s in SEEDS]), np.concatenate([[PK[s][q][k] for q in qids] for s in SEEDS]))
        r["verdict"] = "有区别" if r["ci"][0] > 0 or r["ci"][1] < 0 else "没区别"
        res[k] = r
    agree = {}
    for s in SEEDS:
        b, k_ = [PB[s][q]["hit7"] for q in qids], [PK[s][q]["hit7"] for q in qids]
        agree[s] = dict(both=sum(x and y for x, y in zip(b, k_)), only_bigru=sum(x and not y for x, y in zip(b, k_)),
                        only_bimamba=sum(y and not x for x, y in zip(b, k_)), neither=sum(not x and not y for x, y in zip(b, k_)))
    res["agreement_same_seed"] = agree
    print(label, json.dumps({k: (v.get("diff"), v.get("ci"), v.get("verdict")) for k, v in res.items() if isinstance(v, dict) and "diff" in v}, ensure_ascii=False), flush=True)
    return res


def main():
    out = dict(code_sha256=digest(__file__), seeds=SEEDS, detectors={}, selected={}, epoch200={})
    P = {"selected": {}, "epoch200": {}}; mem_q = {}
    for arm, pre in ARMS.items():
        for view in P:
            P[view][arm] = {}
        mem_q[arm] = {}
        for s in SEEDS:
            name = f"{pre}{s}"
            seal = json.loads((X / "cache" / f"{name}_seal.json").read_text(encoding="utf8"))
            items = torch.load(X / "cache" / f"{name}_val.pt", weights_only=False)
            views = {"selected": lines(X / "cache" / f"{name}_val_native.jsonl"), "epoch200": lines(X / name / "epoch_200/val_preds.jsonl")}
            ms, raw = memory_stats(items); mem_q[arm][s] = raw
            out["detectors"][name] = dict(arm=arm, seed=s, selected_epoch=seal["epoch"], selected_hits=seal["hits"], memory=ms)
            for view, preds in views.items():
                pq = per_query(preds, items)
                P[view][arm][s] = pq
                out["detectors"][name][view] = summarize(pq) | dict(mAP=official_map(preds, items))
            assert out["detectors"][name]["selected"]["first"] == seal["hits"], name
            print(name, seal["epoch"], {v: {k: out["detectors"][name][v][k] for k in ("first", "top10", "mAP")} for v in views}, ms, flush=True)
    for view in P:
        out[view] = compare(P[view]["BiGRU"], P[view]["BiMamba"], view)
        for arm in ARMS:
            ds = [out["detectors"][f"{ARMS[arm]}{s}"][view] for s in SEEDS]
            out[view][f"mean_{arm}"] = {k: round(float(np.mean([d[k] for d in ds])), 2) for k in ("first", "r1_05", "top10", "mAP", "mean_iou", "diversity")}
            out[view][f"mean_{arm}"]["by_length"] = {b: round(float(np.mean([d["by_length"][b]["hits"] for d in ds])), 1) for b in ("short", "mid", "long")}
            out[view][f"mean_{arm}"]["score_auc"] = round(float(np.mean([d["score_auc"] for d in ds])), 3)
        out[view]["mAP_per_seed_diff"] = [round(out["detectors"][f"B{s}"][view]["mAP"] - out["detectors"][f"K{s}"][view]["mAP"], 2) for s in SEEDS]
    out["memory_mean"] = {arm: {k: round(float(np.mean([out["detectors"][f"{ARMS[arm]}{s}"]["memory"][k] for s in SEEDS])), 4)
                                for k in ("adjacent_cos", "inside_outside_sep", "effective_rank")} for arm in ARMS}
    (RUN / "analysis" / "enc_compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("memory_mean",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
