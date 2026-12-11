"""Eighth look at the development-test split (descriptive only). Pre-registered 12/11 (shared notes, "第 8 次看开发测试集：描述性补数");
user: "按这个思路改框架，找到缺失的数据补跑". The report's main metric moves to development-test; this fills the rows that had only
validation numbers. Nothing is selected on test; the final system RRM_noW does not change.

  build   pool3MsemkrmxmF_d23: train / val / val_v0-3 = hard links to pool3Msemkrmxm_d23 (RRM_noRW's input: KAIST orange + green,
          both cross-fitted memories); test_v0-3 = pool3MsemkrmxmF_test_v0-3 without sources {2, 3}; test = link to test_v0.
          Check: drop({2, 3}) of pool3Msemkrmxm_val_v0 equals pool3Msemkrmxm_d23_val_v0.
  train   FINAL_RRMnoRW_s{2023,42,17} (train_xm.py --pointwise --epochs 20 --final) under the GPU lock, one at a time.
  report  protocol B of the seventh look (1,333 queries with features use the system, the 14 without audio the same-seed
          FINAL_RRpoint); every output exactly de-duplicated, top 10; length by the longest reference (<= 3 / 3-10 / > 10 s).
          Rows: KAIST rules K and G (sealed export, no training); the final pool ranked by the detectors' own scores (no training;
          the 14 use the KAIST pool's own scores); KAIST candidates + the final re-ranker (FINAL_RRMnoRW, must reproduce RRM_noRW's
          best epoch and validation first hits); the final system (FINAL_RRMnoW, first hits must equal the seventh look).
Output: RUN/inputs/pool3MsemkrmxmF_d23_* (+ manifest), RUN/final/test_extra_report.json
"""
import json
import os
import sys

import numpy as np
import torch

import bm_check as C
import enc_check as E
from bm_ablate import drop
from common import POOLS, RUN, digest, hit, lines
from final_dedup import SEEDS, js, scores
from win_pool import equal_items
from xmem import link

INP = RUN / "inputs"
OUT, SRC = "pool3MsemkrmxmF_d23", "pool3Msemkrmxm_d23"


def build():
    man = dict(code_sha256=digest(__file__), files={})
    a = [drop(it, {2, 3}) for it in torch.load(INP / "pool3Msemkrmxm_val_v0.pt", weights_only=False)]
    b = torch.load(INP / f"{SRC}_val_v0.pt", weights_only=False)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        equal_items(x, y)
    man["drop_reproduces_d23"] = True
    for f in ["train", "val"] + [f"val_v{k}" for k in range(4)]:
        link(f"{SRC}_{f}", f"{OUT}_{f}", man)
    for k in range(4):
        path = INP / f"{OUT}_test_v{k}.pt"
        items = [drop(it, {2, 3}) for it in torch.load(INP / f"pool3MsemkrmxmF_test_v{k}.pt", weights_only=False)]
        assert len(items) == 1333 and all({int(s) for s in it["source"].tolist()} <= {0, 1} for it in items)
        part = path.with_name(path.name + ".part")
        torch.save(items, part)
        os.replace(part, path)
        man["files"][f"{OUT}_test_v{k}"] = dict(n=len(items), sha256=digest(path))
        print(OUT, k, len(items), flush=True)
    link(f"{OUT}_test_v0", f"{OUT}_test", man)
    (INP / f"{OUT}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def train():
    from xfit_queue import ML, locked
    for s in SEEDS:
        run = f"FINAL_RRMnoRW_s{s}"
        if not (RUN / "runs" / run / "summary.json").exists():
            locked(run, ML, "-B", "-X", "utf8", "train_xm.py", "--versions", OUT, "--name", run, "--seed", s, "--inputs", OUT,
                   "--pointwise", "--epochs", 20, "--final")


def kaist(items, rule):
    rows = {r["qid"]: r for r in lines(POOLS["test"])}
    preds = []
    for it in items:
        r = rows[it["qid"]]; dec = sorted(r["decoder"])
        box = lambda i: [float(dec[i][1]), float(dec[i][2])] if i < 10 else [float(x) for x in r["green"][i - 10][:2]]
        preds.append(dict(qid=it["qid"], pred_relevant_windows=[[*box(i), float(p)] for i, p in r["ranked"][rule][:10]]))
    return preds


def row(preds, items, pools):
    s = C.score(preds, items)
    cover = sum(any(hit(b, it["windows"]) for b in it["boxes"]) for it in pools)
    return dict(first=s["first"], r1=round(100 * s["first"] / len(items), 2), r1_05=s["r1_05"], top10=s["top10"], mAP=s["mAP"],
                by_length={k: v["hits"] for k, v in s["by_length"].items()}, length_n={k: v["n"] for k, v in s["by_length"].items()},
                pool_cover=cover)


def mean_rows(rs):
    m = {k: round(float(np.mean([r[k] for r in rs])), 2) for k in ("first", "r1", "r1_05", "top10", "mAP", "pool_cover")}
    m["by_length"] = {b: round(float(np.mean([r["by_length"][b] for r in rs])), 2) for b in ("short", "mid", "long")}
    m["per_seed"] = {k: [r[k] for r in rs] for k in ("first", "r1_05", "top10", "mAP")}
    return m


def report():
    runs = RUN / "runs"
    out = dict(code_sha256=digest(__file__), protocol="B: 1,333 with features use the system, 14 without audio use FINAL_RRpoint",
               checks={}, rows={})
    for s in SEEDS:
        a, b = js(runs / f"FINAL_RRMnoRW_s{s}/summary.json"), js(runs / f"RRM_noRW_s{s}/summary.json")
        assert a["best_epoch"] == b["best_epoch"] and a["val"]["first"] == b["val"]["first"], s
    out["checks"]["final_noRW_reproduces_validation"] = True
    base = {it["qid"]: it for it in torch.load(INP / "memory_w2.0_test.pt", weights_only=False)}
    now = {it["qid"]: it for it in torch.load(INP / "pool3MsemkrmxmF_d3_test.pt", weights_only=False)}
    krm = {it["qid"]: it for it in torch.load(INP / f"{OUT}_test.pt", weights_only=False)}
    qids = list(base)
    assert len(qids) == 1347 and set(now) == set(krm) and len(now) == 1333
    items_base = [base[q] for q in qids]
    for rule in ("K", "G"):     # rule K ranks only the 10 refined slots, so its pool is source 0
        pools = [dict(windows=it["windows"], boxes=[bx for bx, sr in zip(it["boxes"], it["source"].tolist()) if sr == 0])
                 for it in items_base] if rule == "K" else items_base
        out["rows"][f"kaist_{rule}"] = row(kaist(items_base, rule), items_base, pools)
    assert out["rows"]["kaist_G"]["first"] == 445, out["rows"]["kaist_G"]["first"]
    pool = [now[q] if q in now else base[q] for q in qids]
    out["rows"]["score_only"] = row(C.ranked(pool, [it["score"].tolist() for it in pool]), pool, pool)
    seventh = js(RUN / "final/now_final_report.json")
    hits = {}
    for name, run, src in (("kaist_cands_reranker", "FINAL_RRMnoRW", krm), ("final_system", "FINAL_RRMnoW", now)):
        rs = []
        for s in SEEDS:
            sc, rp = scores(f"{run}_s{s}"), scores(f"FINAL_RRpoint_s{s}")
            items = [src[q] if q in src else base[q] for q in qids]
            x = [sc[q] if q in src else rp[q] for q in qids]
            preds = C.ranked(items, x)
            r = row(preds, items, items)
            hits.setdefault(name, {})[s] = {q: v["hit7"] for q, v in E.per_query(preds, items).items()}
            if name == "final_system":
                assert r["first"] == seventh["seeds"][str(s)]["B_RRM_noW"]["first"], (s, r["first"])
            rs.append(r)
        out["rows"][name] = mean_rows(rs)
    out["checks"]["final_system_reproduces_seventh_look"] = True
    # descriptive: final system - KAIST candidates + re-ranker (the overlapping-window detector's contribution on test),
    # same seeds paired, recording-cluster bootstrap 5000 (seed 62026), as final_full.boot
    vid = {q: base[q]["vid"] for q in qids}
    d = {q: np.mean([hits["final_system"][s][q] - hits["kaist_cands_reranker"][s][q] for s in SEEDS]) for q in qids}
    vids = sorted(set(vid.values())); by = np.array([sum(d[q] for q in qids if vid[q] == v) for v in vids])
    rng = np.random.default_rng(62026); bs = [by[rng.integers(0, len(by), len(by))].sum() for _ in range(5000)]
    out["descriptive_final_minus_kaist_cands_reranker"] = dict(
        diff=round(float(by.sum()), 2), ci95=np.percentile(bs, [2.5, 97.5]).round(1).tolist(),
        per_seed=[sum(hits["final_system"][s].values()) - sum(hits["kaist_cands_reranker"][s].values()) for s in SEEDS])
    out["n"] = 1347
    (RUN / "final/test_extra_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"build": build, "train": train, "report": report}[sys.argv[1]]()
