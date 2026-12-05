"""Sixth look at the test set (CPU): the all-BiMamba final system RRM. Pre-registered 12/05 (shared notes, "RRM 测试集评测（第六次看测试集）");
user: "验证跑完后评一次". The configuration is fixed before this runs: RRM exactly as on validation; nothing is selected on test.

Seeds 2023 / 42 / 17 (as every earlier look); exact dedup on every query. FINAL_RRM_s{S} = train_xm.py --versions/--inputs
pool3MsemkrmxmF --pointwise --epochs 20 --final; it must reproduce RRM_s{S} (best epoch and validation first).
  B (main, completed protocol)  RRM on the 1,333 queries with features, same-seed RRpoint (KAIST pool only) on the 14 without WAV
  A (old protocol)              RRM on the frozen 1,185 cohort, same-seed RRpoint on the other 162
References from final_full_report.json (fifth look, not re-scored): KAIST released, RRpoint, RR3krx under A and B.
Internal, descriptive: RRM - RR3krx first hits, recording-cluster bootstrap 5000 (seed 62026), under A and B.
Output: RUN/final/bm_final_report.json
"""
import json

import numpy as np
import torch

from common import RUN, digest
from final_dedup import SEEDS, js, scores
from final_full import boot, system


def main():
    runs = RUN / "runs"
    out = dict(code_sha256=digest(__file__), checks={}, seeds={})
    for s in SEEDS:
        a, b = js(runs / f"FINAL_RRM_s{s}/summary.json"), js(runs / f"RRM_s{s}/summary.json")
        assert a["best_epoch"] == b["best_epoch"] and a["val"]["first"] == b["val"]["first"], s
    out["checks"]["final_rrm_reproduces_validation"] = True
    base = {it["qid"]: it for it in torch.load(RUN / "inputs/memory_w2.0_test.pt", weights_only=False)}
    full = {it["qid"]: it for it in torch.load(RUN / "inputs/pool3MsemF_test.pt", weights_only=False)}
    old_full = {it["qid"]: it for it in torch.load(RUN / "inputs/pool3semF_test.pt", weights_only=False)}
    cohort = {it["qid"] for it in torch.load(RUN / "inputs/pool3Msem_test.pt", weights_only=False)}
    qids = list(base)
    assert len(qids) == 1347 and len(full) == 1333 and len(cohort) == 1185 and set(full) == set(old_full)
    proto = {"A": cohort, "B": set(full)}
    per = {}
    for s in SEEDS:
        sc = {"RRM": scores(f"FINAL_RRM_s{s}"), "RR3krx": scores(f"FINAL_RR3krx_s{s}"), "RRpoint": scores(f"FINAL_RRpoint_s{s}")}
        pools = {"RRM": full, "RR3krx": old_full}
        out["seeds"][s] = {}; per[s] = {}
        for p, own in proto.items():
            for k in ("RRM", "RR3krx"):
                items = [pools[k][q] if q in own else base[q] for q in qids]
                m, pq = system(items, [sc[k][q] if q in own else sc["RRpoint"][q] for q in qids])
                out["seeds"][s][f"{p}_{k}"] = m
                per[s][f"{p}_{k}"] = {r["qid"]: r["first"] for r in pq}
        print(s, {k: (v["first"], round(v["r1"], 2), v["mAP"]) for k, v in out["seeds"][s].items()}, flush=True)
    ref = js(RUN / "final/final_full_report.json")
    for s in SEEDS:
        for p in proto:
            for f in ("first", "top10", "mAP"):
                assert out["seeds"][s][f"{p}_RR3krx"][f] == ref["seeds"][str(s)][f"{p}_RR3krx"][f], (s, p, f)
    out["checks"]["RR3krx_reproduces_fifth_look"] = True
    vid = {q: base[q]["vid"] for q in qids}
    out["internal_RRM_minus_RR3krx"] = {p: boot(per, f"{p}_RRM", f"{p}_RR3krx", qids, vid) for p in proto}
    mean = lambda key, f: round(float(np.mean([out["seeds"][s][key][f] for s in SEEDS])), 2)
    out["mean"] = {key: {f: mean(key, f) for f in ("first", "r1", "top10", "mAP")} for key in out["seeds"][SEEDS[0]]}
    out["references_fifth_look"] = {k: ref["mean"][k] for k in ("B_RRpoint", "A_RRpoint", "B_RR3krx", "A_RR3krx") if k in ref["mean"]}
    (RUN / "final/bm_final_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("mean", "internal_RRM_minus_RR3krx", "checks")}, indent=1))


if __name__ == "__main__":
    main()
