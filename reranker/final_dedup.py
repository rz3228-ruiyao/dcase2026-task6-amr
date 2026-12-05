"""Final system output step on the test set: RR3sem + exact dedup (CPU; no training). Pre-registered 11/29 (shared notes).

Uses only the sealed FINAL_RR3sem_s{S} / FINAL_RRpoint_s{S} test_scores.json (seals re-checked). System per query: RR3sem on
the 1,185 queries with a pool3sem entry, RRpoint fallback on the other 162 (as final_sem.py). Exact dedup (report 18): sort
by score descending (ties by original candidate order), keep the first copy of each identical (start, end), on all 1,347.
Reports first / top-10 / mAP per seed and mean, before and after, on all 1,347 and on the 1,185 subset.
Checks: "before" equals final_sem_report.json; first box per query identical before / after.
Output: RUN/final/final_dedup_report.json
"""
import json

import numpy as np
import torch

from common import RUN, digest, evaluate

SEEDS = (2023, 42, 17)


def js(p):
    return json.loads(p.read_text(encoding="utf8"))


def scores(run):
    d = js(RUN / "runs" / run / "test_scores.json")
    seal = js(RUN / "runs" / run / "test_seal.json")
    assert seal["sha256"] == digest(RUN / "runs" / run / "test_scores.json"), run
    return dict(zip(d["qids"], d["scores"]))


def dedup(it, s):
    order = sorted(range(len(s)), key=lambda i: -s[i])
    seen, keep = set(), []
    for i in order:
        k = (float(it["boxes"][i][0]), float(it["boxes"][i][1]))
        if k not in seen:
            seen.add(k); keep.append(i)
    keep.sort()
    return dict(it, boxes=[it["boxes"][i] for i in keep], source=it["source"][torch.tensor(keep)]), [s[i] for i in keep]


def main():
    base = {it["qid"]: it for it in torch.load(RUN / "inputs/memory_w2.0_test.pt", weights_only=False)}
    sem = {it["qid"]: it for it in torch.load(RUN / "inputs/pool3sem_test.pt", weights_only=False)}
    qids = list(base)
    ref = js(RUN / "final/final_sem_report.json")
    out = dict(code_sha256=digest(__file__), seeds={}, dup_share=None)
    dup = []
    for s in SEEDS:
        sp, ss = scores(f"FINAL_RRpoint_s{s}"), scores(f"FINAL_RR3sem_s{s}")
        items = [sem[q] if q in sem else base[q] for q in qids]
        sc = [ss[q] if q in sem else sp[q] for q in qids]
        before, pb = evaluate(items, sc, with_map=True)
        for k in ("first", "top10", "mAP"):
            assert before[k] == ref["seeds"][str(s)]["rr3sem"][k], (s, k)
        dd = [dedup(it, x) for it, x in zip(items, sc)]
        di, ds = [d[0] for d in dd], [d[1] for d in dd]
        after, pa = evaluate(di, ds, with_map=True)
        assert all(it["boxes"][r["winner"]] == d["boxes"][q["winner"]] for it, d, r, q in zip(items, di, pb, pa))
        sub = [i for i, q in enumerate(qids) if q in sem]
        b2, _ = evaluate([items[i] for i in sub], [sc[i] for i in sub], with_map=True)
        a2, _ = evaluate([di[i] for i in sub], [ds[i] for i in sub], with_map=True)
        out["seeds"][s] = dict(before=before, after=after, subset1185=dict(before=b2, after=a2))
        if s == SEEDS[0]:
            dup = [len(it["boxes"]) - len(d["boxes"]) for it, d in zip(items, di)]
        print(s, json.dumps(dict(before={k: before[k] for k in ("first", "top10", "mAP")},
                                 after={k: after[k] for k in ("first", "top10", "mAP")})), flush=True)
    out["dup_share"] = dict(queries_with_duplicates=round(float(np.mean([d > 0 for d in dup])), 3), mean_removed=round(float(np.mean(dup)), 2))
    m = lambda k, f, sub=False: round(float(np.mean([(out["seeds"][s]["subset1185"] if sub else out["seeds"][s])[k][f] for s in SEEDS])), 2)
    out["mean"] = {k: dict(first=m(k, "first"), r1=m(k, "r1"), top10=m(k, "top10"), mAP=m(k, "mAP")) for k in ("before", "after")}
    out["mean_subset1185"] = {k: dict(first=m(k, "first", True), top10=m(k, "top10", True), mAP=m(k, "mAP", True)) for k in ("before", "after")}
    (RUN / "final/final_dedup_report.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("mean", "mean_subset1185", "dup_share")}, indent=1))


if __name__ == "__main__":
    main()
