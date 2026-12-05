"""Hyper-parameter ablations of the all-BiMamba final system RRM (pre-registered 12/05, shared notes "RRM 超参数消融"; user: "补").
Runs after bm_queue.py (waits for its event bm_queue_completed). Serial; idempotent; resumable. Validation only.
Pause: create xfit/STOP_REQUESTED.
  1 bm_hp.py -> pool3Msemkrmxm_{w1,w4,m2d,both}
  2 re-rankers, 12 seeds each, RRM recipe with one change: RRM_w1 / RRM_w4 / RRM_m2d / RRM_both (pools), RRM_d64 / RRM_d256
    (--d), RRM_l2 (--layers 2)
  3 bm2_check.py -> analysis/bm2.json
"""
import json
import time

from bm_queue import ALL, P
from ex_queue import AN, INP, RUNS
from kfit_queue import cpu
from xfit_queue import ML, X, check_stop, event, locked

ARMS = {"RRM_w1": (f"{P}_w1", []), "RRM_w4": (f"{P}_w4", []), "RRM_m2d": (f"{P}_m2d", []), "RRM_both": (f"{P}_both", []),
        "RRM_d64": (P, ["--d", "64"]), "RRM_d256": (P, ["--d", "256"]), "RRM_l2": (P, ["--layers", "2"])}


def done_first():
    ev = (X / "events.jsonl").read_text(encoding="utf8").splitlines()
    return any(json.loads(l).get("state") == "bm_queue_completed" for l in ev if l.strip())


def main():
    while not done_first():
        check_stop(); time.sleep(60)
    event("bm2_start")
    if not all((INP / f"{P}_{v}_manifest.json").exists() for v in ("w1", "w4", "m2d", "both")):
        cpu("bm_hp.py")
    for name, (prefix, flags) in ARMS.items():
        for s in ALL:
            run = f"{name}_s{s}"
            if (RUNS / run / "summary.json").exists():
                continue
            locked(run, ML, "-B", "-X", "utf8", "train_xm.py", "--versions", prefix, "--name", run, "--seed", s, "--inputs", prefix,
                   "--pointwise", "--epochs", 20, *flags)
        event("bm2_arm_done", arm=name)
    if not (AN / "bm2.json").exists():
        cpu("bm2_check.py")
    event("bm2_queue_completed")


if __name__ == "__main__":
    main()
