"""Fifth look at the test set (CPU): every system under the old and the completed protocol. Pre-registered 11/30 (shared notes,
"测试集补齐到 1,333 条并第五次打分"); user: "直接补齐输入以后打分".

Systems (seeds 2023 / 42 / 17; exact dedup on every query): RRpoint (FINAL_RRpoint, KAIST pool only, all 1,347), RR3 / RR3sem / RR3kxm
(sealed FINAL weights re-scored on the 1,333-query inputs by repredict.py -> FULL_FINAL_*), RR3krx (FINAL_RR3krx, trained on
pool3semkrxmF with --final).
  A (old protocol)  system on the frozen 1,185 cohort, same-seed RRpoint on the other 162   (= the four earlier looks)
  B (completed)     system on the 1,333 queries with features, same-seed RRpoint on the 14 without WAV
Checks: under A, RR3sem and RR3kxm reproduce final_kxm_report.json per seed (first, top10, mAP); FINAL_RR3krx reproduces RR3krx
(best epoch, validation first); FULL_* re-scores passed their sealed-score check.
Paired: RR3krx - RR3kxm first hits (seed-averaged per query), 95% interval from 5,000 recording-cluster resamples (seed 62026),
under A and B. Descriptive: each system vs RRpoint on the 148 added queries.
Output: RUN/final/final_full_report.json
"""
import json

import numpy as np
import torch

from common import RUN, digest, evaluate
from final_dedup import SEEDS, dedup, js, scores

SYS = {"RRpoint": "FINAL_RRpoint_s{}", "RR3": "FULL_FINAL_RR3_s{}", "RR3sem": "FULL_FINAL_RR3sem_s{}", "RR3kxm": "FULL_FINAL_RR3kxm_s{}",
       "RR3krx": "FINAL_RR3krx_s{}"}


def system(items, sc):
    dd = [dedup(it, x) for it, x in zip(items, sc)]
    return evaluate([d[0] for d in dd], [d[1] for d in dd], with_map=True)


def boot(per, a, b, keep, vid):
    d = {q: np.mean([per[s][a][q] - per[s][b][q] for s in SEEDS]) for q in keep}
    vids = sorted({vid[q] for q in keep}); by = np.array([sum(d[q] for q in keep if vid[q] == v) for v in vids])
    rng = np.random.default_rng(62026); bs = [by[rng.integers(0, len(by), len(by))].sum() for _ in range(5000)]
    return dict(n=len(keep), diff=round(float(by.sum()), 2), ci95=np.percentile(bs, [2.5, 97.5]).round(2).tolist(),
                per_seed=[sum(per[s][a][q] for q in keep) - sum(per[s][b][q] for q in keep) for s in SEEDS])


def main():
    runs = RUN / "runs"
    out = dict(code_sha256=digest(__file__), checks={}, seeds={})
    for s in SEEDS:
        a, b = js(runs / f"FINAL_RR3krx_s{s}/summary.json"), js(runs / f"RR3krx_s{s}/summary.json")
        assert a["best_epoch"] == b["best_epoch"] and a["val"]["first"] == b["val"]["first"], s
        for n in ("RR3", "RR3sem", "RR3kxm"):
            c = js(runs / f"FULL_FINAL_{n}_s{s}/check.json")
            assert c["top10_identical_on_sealed"] and c["max_abs_diff_on_sealed"] <= 1e-4 and c["n"] == 1333, (n, s)
    out["checks"]["final_rr3krx_reproduces_validation"] = True
    base = {it["qid"]: it for it in torch.load(RUN / "inputs/memory_w2.0_test.pt", weights_only=False)}
    full = {it["qid"]: it for it in torch.load(RUN / "inputs/pool3semF_test.pt", weights_only=False)}
    cohort = {it["qid"] for it in torch.load(RUN / "inputs/pool3sem_test.pt", weights_only=False)}
    qids = list(base); added = [q for q in qids if q in full and q not in cohort]
    assert len(qids) == 1347 and len(full) == 1333 and len(cohort) == 1185 and len(added) == 148
    proto = {"A": cohort, "B": set(full)}
    ref = js(RUN / "final/final_kxm_report.json")
    per = {}
    for s in SEEDS:
        sc = {k: scores(v.format(s)) for k, v in SYS.items()}
        out["seeds"][s] = {}; per[s] = {}
        for p, own in proto.items():
            for k in SYS:
                use = (lambda q: k != "RRpoint" and q in own)
                items = [full[q] if use(q) else base[q] for q in qids]
                m, pq = system(items, [sc[k][q] if use(q) else sc["RRpoint"][q] for q in qids])
                out["seeds"][s][f"{p}_{k}"] = m
                per[s][f"{p}_{k}"] = {r["qid"]: r["first"] for r in pq}
        for k, r in (("RR3sem", "rr3sem"), ("RR3kxm", "rr3kxm")):
            for f in ("first", "top10", "mAP"):
                assert out["seeds"][s][f"A_{k}"][f] == ref["seeds"][str(s)][r][f], (s, k, f)
        print(s, {k: (v["first"], v["mAP"]) for k, v in out["seeds"][s].items()}, flush=True)
    out["checks"]["A_reproduces_final_kxm_report"] = True
    vid = {q: base[q]["vid"] for q in qids}
    out["paired_RR3krx_minus_RR3kxm"] = {p: boot(per, f"{p}_RR3krx", f"{p}_RR3kxm", qids, vid) for p in proto}
    out["paired_B_minus_A_RR3krx"] = boot(per, "B_RR3krx", "A_RR3krx", qids, vid)
    out["added148"] = {k: round(float(np.mean([sum(per[s][f"B_{k}"][q] for q in added) for s in SEEDS])), 2) for k in SYS}
    mean = lambda key, f: round(float(np.mean([out["seeds"][s][key][f] for s in SEEDS])), 2)
    out["mean"] = {key: {f: mean(key, f) for f in ("first", "r1", "top10", "mAP")} for key in out["seeds"][SEEDS[0]]}
    (RUN / "final/final_full_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("mean", "paired_RR3krx_minus_RR3kxm", "paired_B_minus_A_RR3krx", "added148", "checks")}, indent=1))


if __name__ == "__main__":
    main()
