"""Seventh look at the test set (CPU): the new final system RRM_noW chosen by the detector-window study (win.json, 12/10).
Pre-registered 12/10 (shared notes, "新最终系统 RRM_noW 测试集评测（第七次看测试集）"); user: "评估测试集". Nothing is selected on test.

  build   pool3MsemkrmxmF_d3: train / val / val_v0-3 = hard links to pool3Msemkrmxm_d3 (the inputs of RRM_noW, bm_ablate d3);
          test_v0-3 = pool3MsemkrmxmF_test_v0-3 without any candidate of source 3 (bm_ablate.drop), test = link to test_v0.
          Checks: drop({3}) of pool3Msemkrmxm_val_v0 equals pool3Msemkrmxm_d3_val_v0 (same filter); test keeps sources {0,1,2}.
  report  FINAL_RRMnoW_s{2023,42,17} (train_xm.py --versions/--inputs pool3MsemkrmxmF_d3 --pointwise --epochs 20 --final) must
          reproduce RRM_noW_s{S} (best epoch and validation first); FINAL_RRM_s{S} re-scored must reproduce the sixth look.
          B (main): RRM_noW on the 1,333 queries with features, same-seed RRpoint on the 14 without WAV; A (old): frozen 1,185 cohort.
          Descriptive: RRM_noW - RRM, recording-cluster bootstrap 5000 (seed 62026), under A and B.
Output: RUN/inputs/pool3MsemkrmxmF_d3_manifest.json, RUN/final/now_final_report.json
"""
import json
import os
import sys

import numpy as np
import torch

from bm_ablate import drop
from common import RUN, digest
from final_dedup import SEEDS, js, scores
from final_full import boot, system
from win_pool import equal_items
from xmem import link

INP = RUN / "inputs"
OUT, SRC = "pool3MsemkrmxmF_d3", "pool3Msemkrmxm_d3"
VAL = [f"val_v{k}" for k in range(4)]
TEST = [f"test_v{k}" for k in range(4)]


def build():
    man = dict(code_sha256=digest(__file__), files={})
    a = [drop(it, {3}) for it in torch.load(INP / "pool3Msemkrmxm_val_v0.pt", weights_only=False)]
    b = torch.load(INP / f"{SRC}_val_v0.pt", weights_only=False)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        equal_items(x, y)
    man["drop_reproduces_bm_ablate_d3"] = True
    for f in ["train", "val"] + VAL:
        link(f"{SRC}_{f}", f"{OUT}_{f}", man)
    for f in TEST:
        path = INP / f"{OUT}_{f}.pt"
        items = [drop(it, {3}) for it in torch.load(INP / f"pool3MsemkrmxmF_{f}.pt", weights_only=False)]
        assert all({int(s) for s in it["source"].tolist()} <= {0, 1, 2} for it in items)
        part = path.with_name(path.name + ".part")
        torch.save(items, part)
        assert len(torch.load(part, weights_only=False)) == len(items) == 1333
        os.replace(part, path)
        man["files"][f"{OUT}_{f}"] = dict(n=len(items), sha256=digest(path))
        print(OUT, f, len(items), flush=True)
    link(f"{OUT}_test_v0", f"{OUT}_test", man)
    (INP / f"{OUT}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


def report():
    runs = RUN / "runs"
    out = dict(code_sha256=digest(__file__), checks={}, seeds={})
    for s in SEEDS:
        a, b = js(runs / f"FINAL_RRMnoW_s{s}/summary.json"), js(runs / f"RRM_noW_s{s}/summary.json")
        assert a["best_epoch"] == b["best_epoch"] and a["val"]["first"] == b["val"]["first"], s
    out["checks"]["final_rrmnow_reproduces_validation"] = True
    base = {it["qid"]: it for it in torch.load(INP / "memory_w2.0_test.pt", weights_only=False)}
    full = {it["qid"]: it for it in torch.load(INP / "pool3MsemF_test.pt", weights_only=False)}
    now = {it["qid"]: it for it in torch.load(INP / f"{OUT}_test.pt", weights_only=False)}
    assert set(now) == set(full)
    pools = {"RRM_noW": now, "RRM": full}
    cohort = {it["qid"] for it in torch.load(INP / "pool3Msem_test.pt", weights_only=False)}
    qids = list(base)
    assert len(qids) == 1347 and len(full) == 1333 and len(cohort) == 1185
    proto = {"A": cohort, "B": set(full)}
    ref = js(RUN / "final/bm_final_report.json")
    per = {}
    for s in SEEDS:
        sc = {"RRM_noW": scores(f"FINAL_RRMnoW_s{s}"), "RRM": scores(f"FINAL_RRM_s{s}"), "RRpoint": scores(f"FINAL_RRpoint_s{s}")}
        out["seeds"][s] = {}; per[s] = {}
        for p, own in proto.items():
            for k in ("RRM_noW", "RRM"):
                items = [pools[k][q] if q in own else base[q] for q in qids]
                x = [sc[k][q] if q in own else sc["RRpoint"][q] for q in qids]
                assert all(len(v) == len(it["boxes"]) for it, v in zip(items, x)), (s, p, k)
                m, pq = system(items, x)
                out["seeds"][s][f"{p}_{k}"] = m
                per[s][f"{p}_{k}"] = {r["qid"]: r["first"] for r in pq}
            for f in ("first", "top10", "mAP"):
                assert out["seeds"][s][f"{p}_RRM"][f] == ref["seeds"][str(s)][f"{p}_RRM"][f], (s, p, f)
        print(s, {k: (v["first"], round(v["r1"], 2), v["mAP"]) for k, v in out["seeds"][s].items()}, flush=True)
    out["checks"]["RRM_reproduces_sixth_look"] = True
    vid = {q: base[q]["vid"] for q in qids}
    out["internal_RRMnoW_minus_RRM"] = {p: boot(per, f"{p}_RRM_noW", f"{p}_RRM", qids, vid) for p in proto}
    mean = lambda key, f: round(float(np.mean([out["seeds"][s][key][f] for s in SEEDS])), 2)
    out["mean"] = {key: {f: mean(key, f) for f in ("first", "r1", "top10", "mAP")} for key in out["seeds"][SEEDS[0]]}
    (RUN / "final/now_final_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("mean", "internal_RRMnoW_minus_RRM", "checks")}, indent=1))


if __name__ == "__main__":
    {"build": build, "report": report}[sys.argv[1]]()
