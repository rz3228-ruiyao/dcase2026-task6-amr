"""Hyper-parameter ablations of RRM (CPU). Pre-registered 12/05 (shared notes, "RRM 超参数消融"). Validation only (341).
Differences are ARM - RRM; same verdict rule and bootstrap as bm_check.py ("这一项有用" here means: the RRM setting beats this
alternative by >= 3 with >= 8 of 12 seeds; "这一项有害" means the alternative is better).
Usage: bm2_check.py      Output: RUN/analysis/bm2.json
"""
import json

from bm2_queue import ARMS
from bm_check import ALL, system
from common import RUN, digest
from dmrep import NEW, OLD, paired, per


def main():
    out = dict(code_sha256=digest(__file__), systems={}, paired={})
    base = per("RRM", ALL)
    for name, (prefix, _) in ARMS.items():
        out["systems"][name] = system(name, prefix)
        p = paired(per(name, ALL), base, ALL, 8)
        pos, neg = sum(x > 0 for x in p["per_seed"]), sum(x < 0 for x in p["per_seed"])
        p["verdict"] = "这一项有用" if p["diff"] <= -3 and neg >= 8 else "这一项有害" if p["diff"] >= 3 and pos >= 8 else "测不出"
        p["halves"] = {h: paired(per(name, ss), per("RRM", ss), ss, 4)["diff"] for h, ss in (("old6", OLD), ("new6", NEW))}
        out["paired"][name] = p
        print(name, out["systems"][name]["first"], p["diff"], p["verdict"], flush=True)
    (RUN / "analysis" / "bm2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf8")


if __name__ == "__main__":
    main()
