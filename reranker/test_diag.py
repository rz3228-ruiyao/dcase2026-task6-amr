"""Ninth look at the development-test split: why is the overlapping-window detector's step not measurable there?
Diagnostic only; pre-registered 12/11 (shared notes, "第 9 次看开发测试集：诊断"). User: "从现在开始都不改最终系统了，只是看看
到底是啥问题", "先补到12个看". The final system is frozen; the locked 3-seed test numbers stay; this adds the 12-seed estimate.

  train   9 more re-ranker seeds (7 99 123 11 13 19 29 31 37), one at a time under the GPU lock:
          FINAL_RRMnoW_s{S}  (train_xm.py, inputs pool3MsemkrmxmF_d3, the final system)
          FINAL_RRMnoRW_s{S} (train_xm.py, inputs pool3MsemkrmxmF_d23, KAIST candidates + the final re-ranker)
          FINAL_RRpoint_s{S} (train.py on memory_w2.0; used only for the 14 queries without audio)
          all --pointwise --epochs 20 --final. A run that dies is moved to rerank_v2/failed/ and restarted (at most 2 more times).
  report  (1) 12-seed means on development-test, protocol B of the seventh look (1,333 with features use the system, the 14
          without audio the same-seed FINAL_RRpoint), outputs exactly de-duplicated; final - KAIST candidates + re-ranker:
          recording-cluster bootstrap 5000 (seed 62026), seeds up / down, the validation rule (>= 3 and >= 8/12) as a description.
          Checks: FINAL_RRMnoW / FINAL_RRMnoRW reproduce RRM_noW / RRM_noRW (best epoch, validation first hits); seeds 2023 / 42 / 17
          reproduce final/test_extra_report.json.
          (2) churn, development-test and validation (12 seeds each): per seed, queries whose first hit appears (gain) or
          disappears (loss) when the detector's candidates are added; for those, whether the final system's top interval is a
          detector-only candidate (not among the KAIST candidates of that query); and, over the queries only the detector's
          candidates cover, the share whose top interval is a hit.
Output: RUN/final/test_diag_report.json
"""
import json
import shutil
import sys
from datetime import datetime

import numpy as np
import torch

import bm_check as C
import enc_check as E
from common import RUN, digest, hit
from final_dedup import js, scores

SEEDS = (2023, 42, 17, 7, 99, 123, 11, 13, 19, 29, 31, 37)
NEW = SEEDS[3:]
INP = RUN / "inputs"
RUNS = RUN / "runs"


def train():
    from xfit_queue import ML, locked
    for s in NEW:
        jobs = [(f"FINAL_RRMnoW_s{s}", ["train_xm.py", "--versions", "pool3MsemkrmxmF_d3", "--inputs", "pool3MsemkrmxmF_d3"]),
                (f"FINAL_RRMnoRW_s{s}", ["train_xm.py", "--versions", "pool3MsemkrmxmF_d23", "--inputs", "pool3MsemkrmxmF_d23"]),
                (f"FINAL_RRpoint_s{s}", ["train.py"])]
        for run, head in jobs:
            for attempt in range(3):
                if (RUNS / run / "summary.json").exists():
                    break
                if (RUNS / run).exists():
                    dest = RUN / "failed" / f"{run}_crash_{datetime.now():%Y%m%d-%H%M%S}"
                    shutil.move(str(RUNS / run), str(dest))
                    print("moved", run, "->", dest, flush=True)
                try:
                    locked(run, ML, "-B", "-X", "utf8", *head, "--name", run, "--seed", s, "--pointwise", "--epochs", 20, "--final")
                except SystemExit as e:
                    print("attempt", attempt + 1, "failed:", e, flush=True)
            assert (RUNS / run / "summary.json").exists(), run


def top_is_detector_only(pred, kaist_boxes):
    top = pred["pred_relevant_windows"][0][:2]
    return tuple(map(float, top)) not in kaist_boxes


def churn(final_items, kaist_items, final_scores, kaist_scores):
    """final_scores / kaist_scores: list over seeds of lists aligned with the items."""
    kb = [{tuple(map(float, b)) for b in it["boxes"]} for it in kaist_items]
    new_cov = [i for i, (f, k) in enumerate(zip(final_items, kaist_items))
               if any(hit(b, f["windows"]) for b in f["boxes"]) and not any(hit(b, k["windows"]) for b in k["boxes"])]
    rows = []
    for fs, ks in zip(final_scores, kaist_scores):
        pf, pk = C.ranked(final_items, fs), C.ranked(kaist_items, ks)
        hf = [hit(p["pred_relevant_windows"][0][:2], it["windows"]) for p, it in zip(pf, final_items)]
        hk = [hit(p["pred_relevant_windows"][0][:2], it["windows"]) for p, it in zip(pk, kaist_items)]
        gain = [i for i in range(len(hf)) if hf[i] and not hk[i]]
        loss = [i for i in range(len(hf)) if hk[i] and not hf[i]]
        det = [top_is_detector_only(p, k) for p, k in zip(pf, kb)]
        rows.append(dict(gain=len(gain), loss=len(loss), net=len(gain) - len(loss),
                         gain_top_detector_only=sum(det[i] for i in gain), loss_top_detector_only=sum(det[i] for i in loss),
                         top_detector_only_all=sum(det), new_cover_hit=sum(hf[i] for i in new_cov)))
    m = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}
    m["new_cover_queries"] = len(new_cov)
    m["new_cover_hit_share"] = round(m["new_cover_hit"] / max(1, len(new_cov)), 3)
    m["per_seed"] = rows
    return m


def report():
    out = dict(code_sha256=digest(__file__), seeds=SEEDS, checks={}, test={}, churn={})
    for s in NEW:
        for a, b in (("FINAL_RRMnoW", "RRM_noW"), ("FINAL_RRMnoRW", "RRM_noRW")):
            x, y = js(RUNS / f"{a}_s{s}/summary.json"), js(RUNS / f"{b}_s{s}/summary.json")
            assert x["best_epoch"] == y["best_epoch"] and x["val"]["first"] == y["val"]["first"], (a, s)
    out["checks"]["final_runs_reproduce_validation"] = True
    base = {it["qid"]: it for it in torch.load(INP / "memory_w2.0_test.pt", weights_only=False)}
    now = {it["qid"]: it for it in torch.load(INP / "pool3MsemkrmxmF_d3_test.pt", weights_only=False)}
    krm = {it["qid"]: it for it in torch.load(INP / "pool3MsemkrmxmF_d23_test.pt", weights_only=False)}
    qids = list(base); vid = {q: base[q]["vid"] for q in qids}
    assert len(qids) == 1347 and set(now) == set(krm) and len(now) == 1333
    extra = js(RUN / "final/test_extra_report.json")["rows"]
    items = {"final_system": [now[q] if q in now else base[q] for q in qids],
             "kaist_cands_reranker": [krm[q] if q in krm else base[q] for q in qids]}
    run_of = {"final_system": "FINAL_RRMnoW", "kaist_cands_reranker": "FINAL_RRMnoRW"}
    sc, hits = {}, {}
    for name, its in items.items():
        rs = []
        sc[name] = []
        for s in SEEDS:
            a, rp = scores(f"{run_of[name]}_s{s}"), scores(f"FINAL_RRpoint_s{s}")
            src = now if name == "final_system" else krm
            x = [a[q] if q in src else rp[q] for q in qids]
            sc[name].append(x)
            preds = C.ranked(its, x)
            m = C.score(preds, its)
            hits.setdefault(name, {})[s] = {q: v["hit7"] for q, v in E.per_query(preds, its).items()}
            rs.append(dict(first=m["first"], top10=m["top10"], mAP=m["mAP"], r1_05=m["r1_05"],
                           by_length={k: v["hits"] for k, v in m["by_length"].items()}))
        for j, s in enumerate(SEEDS[:3]):
            assert rs[j]["first"] == extra[name]["per_seed"]["first"][j], (name, s)
        out["test"][name] = dict(
            first=round(float(np.mean([r["first"] for r in rs])), 2), r1=round(100 * float(np.mean([r["first"] for r in rs])) / 1347, 2),
            top10=round(float(np.mean([r["top10"] for r in rs])), 2), mAP=round(float(np.mean([r["mAP"] for r in rs])), 2),
            r1_05=round(float(np.mean([r["r1_05"] for r in rs])), 2),
            by_length={b: round(float(np.mean([r["by_length"][b] for r in rs])), 2) for b in ("short", "mid", "long")},
            first_per_seed=[r["first"] for r in rs])
    out["checks"]["first_three_seeds_reproduce_test_extra"] = True
    d = {q: np.mean([hits["final_system"][s][q] - hits["kaist_cands_reranker"][s][q] for s in SEEDS]) for q in qids}
    vids = sorted(set(vid.values())); by = np.array([sum(d[q] for q in qids if vid[q] == v) for v in vids])
    rng = np.random.default_rng(62026); bs = [by[rng.integers(0, len(by), len(by))].sum() for _ in range(5000)]
    ps = [a - b for a, b in zip(out["test"]["final_system"]["first_per_seed"], out["test"]["kaist_cands_reranker"]["first_per_seed"])]
    diff = round(float(by.sum()), 2); up, down = sum(x > 0 for x in ps), sum(x < 0 for x in ps)
    out["test"]["final_minus_kaist_cands_reranker"] = dict(
        diff=diff, ci95=np.percentile(bs, [2.5, 97.5]).round(1).tolist(), per_seed=ps, up=up, down=down,
        rule=("better" if diff >= 3 and up >= 8 else "worse" if diff <= -3 and down >= 8 else "not measurable"))
    out["churn"]["test"] = churn(items["final_system"], items["kaist_cands_reranker"], sc["final_system"], sc["kaist_cands_reranker"])
    vf = torch.load(INP / "pool3Msemkrmxm_d3_val.pt", weights_only=False)
    vk = torch.load(INP / "pool3Msemkrmxm_d23_val.pt", weights_only=False)
    assert [x["qid"] for x in vf] == [x["qid"] for x in vk]

    def vscores(run, its):
        v = js(RUNS / run / "val_scores.json"); m = dict(zip(v["qids"], v["scores"]))
        return [m[it["qid"]] for it in its]
    out["churn"]["validation"] = churn(vf, vk, [vscores(f"RRM_noW_s{s}", vf) for s in SEEDS], [vscores(f"RRM_noRW_s{s}", vk) for s in SEEDS])
    (RUN / "final/test_diag_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("checks",)} | {"test": {k: {x: v.get(x) for x in ("first", "r1", "top10", "mAP", "diff", "ci95", "per_seed", "up", "down", "rule", "first_per_seed")} for k, v in out["test"].items()},
                      "churn": {k: {x: v[x] for x in v if x != "per_seed"} for k, v in out["churn"].items()}}, indent=1))


if __name__ == "__main__":
    {"train": train, "report": report}[sys.argv[1]]()
