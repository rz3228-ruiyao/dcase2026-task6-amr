"""Replication of RR3dmin vs RR3sem on fresh seeds 11 / 13 / 19 / 29 / 31 / 37 (pre-registered 11/29, shared notes).
Trains both arms (RR3sem: train.py --inputs pool3sem; RR3dmin: train_xm.py --versions pool3semdm --inputs pool3semdmin),
validation only, then the paired comparison (criterion: >= +3 with >= 4 of 6 seeds up). Output: RUN/analysis/dmrep_compare.json
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from common import RUN, digest, evaluate, lines
from pool6_check import dedup

HERE = Path(__file__).resolve().parent
NEW = (11, 13, 19, 29, 31, 37)
OLD = (2023, 42, 17, 7, 99, 123)
py = sys.executable
COMMON = ["--pointwise", "--epochs", "20"]
ARMS = {"RR3sem": ["train.py", "--inputs", "pool3sem"],
        "RR3dmin": ["train_xm.py", "--versions", "pool3semdm", "--inputs", "pool3semdmin"]}


def train():
    for s in NEW:
        for arm, cmd in ARMS.items():
            run = f"{arm}_s{s}"
            if (RUN / "runs" / run / "summary.json").exists():
                continue
            code = subprocess.call([py, "-B", str(HERE / "run_locked.py"), run, "--", py, "-B", "-X", "utf8", cmd[0], "--name", run,
                                    "--seed", str(s), *cmd[1:], *COMMON], cwd=str(HERE))
            print("EXIT", run, code, flush=True)
            if code != 0:
                raise SystemExit(f"{run} failed with {code}")


def per(name, seeds):
    return {s: {r["qid"]: (r["vid"], r["first"]) for r in lines(RUN / "runs" / f"{name}_s{s}" / "val_per_query.jsonl")} for s in seeds}


def paired(A, B, seeds, need):
    qids = sorted(B[seeds[0]]); vid = {q: B[seeds[0]][q][0] for q in qids}
    d = {q: np.mean([A[s][q][1] for s in seeds]) - np.mean([B[s][q][1] for s in seeds]) for q in qids}
    vids = sorted(set(vid.values())); by = np.array([sum(d[q] for q in qids if vid[q] == v) for v in vids])
    rng = np.random.default_rng(62026); bs = [by[rng.integers(0, len(by), len(by))].sum() for _ in range(5000)]
    ps = [sum(A[s][q][1] for q in qids) - sum(B[s][q][1] for q in qids) for s in seeds]
    ok = by.sum() >= 3 and sum(x > 0 for x in ps) >= need
    return dict(diff=round(float(by.sum()), 2), ci=np.percentile(bs, [2.5, 97.5]).round(1).tolist(), per_seed=ps, passed=bool(ok))


def mapd(name, seeds):
    items = torch.load(RUN / "inputs" / "pool3sem_val.pt", weights_only=False)
    out = []
    for s in seeds:
        v = json.loads((RUN / "runs" / f"{name}_s{s}" / "val_scores.json").read_text(encoding="utf8"))
        sc = dict(zip(v["qids"], v["scores"])); scores = [sc[it["qid"]] for it in items]
        dd = [dedup(it, x) for it, x in zip(items, scores)]
        out.append(evaluate([d[0] for d in dd], [d[1] for d in dd], with_map=True)[0]["mAP"])
    return round(float(np.mean(out)), 2)


def main():
    train()
    res = dict(code_sha256=digest(__file__), new_seeds=NEW)
    for arm in ARMS:
        res[arm] = dict(first=[json.loads((RUN / "runs" / f"{arm}_s{s}" / "summary.json").read_text())["val"]["first"] for s in NEW],
                        mAP_dedup=mapd(arm, NEW))
        res[arm]["mean"] = round(float(np.mean(res[arm]["first"])), 2)
    res["replication"] = paired(per("RR3dmin", NEW), per("RR3sem", NEW), NEW, 4)
    both = NEW + OLD
    res["all12_reference"] = paired(per("RR3dmin", both), per("RR3sem", both), both, 8)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    (RUN / "analysis" / "dmrep_compare.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
