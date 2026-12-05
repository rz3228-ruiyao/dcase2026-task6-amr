"""Sixth look at the test set for the all-BiMamba final system RRM (pre-registered 12/05, shared notes "RRM 测试集评测（第六次看测试集）";
user: "验证跑完后评一次"). Starts only after bm_queue_completed AND bm2_queue_completed. Serial; idempotent; resumable.
Pause: create xfit/STOP_REQUESTED.
  1 xfit_fulltest.py (GPU, inference only; pass 1 must reproduce the sealed 1,185 cache): RM2023, WM2023, RM2023f0-3
  2 bm_fullpool.py -> pool3MF / pool3MsemF / pool3MsemkrmxmF (1,333 test queries)
  3 FINAL_RRM_s{2023,42,17}: train_xm.py --versions/--inputs pool3MsemkrmxmF --pointwise --epochs 20 --final
  4 bm_final.py -> final/bm_final_report.json
"""
import json
import time

from ex_queue import INP, RUNS
from kfit_queue import cpu
from xfit_queue import DL, FVDIR, ML, X, check_stop, event, locked

SEEDS = (2023, 42, 17)
P = "pool3MsemkrmxmF"


def ready():
    ev = [json.loads(l).get("state") for l in (X / "events.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    return "bm_queue_completed" in ev and "bm2_queue_completed" in ev


def main():
    while not ready():
        check_stop(); time.sleep(60)
    event("bm_test_start")
    for name in ("RM2023", "WM2023", *[f"RM2023f{k}" for k in range(4)]):
        if not (X / "full_test_cache" / f"{name}_seal.json").exists():
            locked("FullTest_" + name, DL, "-B", "-X", "utf8", FVDIR / "xfit_fulltest.py", name, cwd=FVDIR)
    if not (INP / f"{P}_manifest.json").exists():
        cpu("bm_fullpool.py")
    for s in SEEDS:
        run = f"FINAL_RRM_s{s}"
        if not (RUNS / run / "summary.json").exists():
            locked(run, ML, "-B", "-X", "utf8", "train_xm.py", "--versions", P, "--name", run, "--seed", s, "--inputs", P,
                   "--pointwise", "--epochs", 20, "--final")
    if not (RUNS.parent / "final" / "bm_final_report.json").exists():
        cpu("bm_final.py")
    event("bm_test_queue_completed")


if __name__ == "__main__":
    main()
