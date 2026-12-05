"""All-BiMamba final system RRM and the two-block ablations (pre-registered 12/05, shared notes "全 BiMamba 最终系统（RRM）+ 两块逐项
消融"; user: "所有bigru都换成bimamba", "两块大修改单独看，每块的每一个改动做ablation"). Serial; idempotent; resumable.
Validation only (the test split of pool3M is built but never scored here). Pause: create xfit/STOP_REQUESTED. --prep: stop after step 3 (caches and pools only).

  1 caches of the report-22 BiMamba detectors (xfit_cache.py, GPU via run_locked): RM2023, WM2023, RM2023f0-3
  2 bm_pool.py -> pool3M; xin.py sem --base pool3M -> pool3Msem; gmemb.py K2023f (stride 1) -> pool3Msemkxm;
    gmemb.py RM2023f (stride 2) -> pool3Msemrmxm; mmerge.py -> pool3Msemkrmxm
  3 bm_ablate.py -> pool3Msemkrmxm_{d0,d1,d2,d3,d23,kmem,nosem,inside,noxf}
  4 re-rankers, 12 seeds each, RR3krx recipe (train_xm.py --versions P --inputs P --pointwise --epochs 20) with one change per arm
  5 bm_check.py -> analysis/bm.json
"""
import sys

from dmrep import NEW, OLD
from ex_queue import AN, INP, RUNS, need
from kfit_queue import cpu
from xfit_queue import DL, FVDIR, ML, X, check_stop, event, locked

ALL = OLD + NEW
P = "pool3Msemkrmxm"
ARMS = {  # name: (input prefix, flags replacing / added to the recipe)
    "RRM": (P, []),
    "RRM_noO": (f"{P}_d0", []), "RRM_noG": (f"{P}_d1", []), "RRM_noR": (f"{P}_d2", []), "RRM_noW": (f"{P}_d3", []),
    "RRM_noRW": (f"{P}_d23", []), "RRM_kmem": (f"{P}_kmem", []),
    "RRM_list": (P, ["listwise"]), "RRM_notext": (P, ["--no-text"]), "RRM_noset": (P, ["--no-set"]), "RRM_nop": (P, ["--no-p"]),
    "RRM_nosem": (f"{P}_nosem", []), "RRM_inside": (f"{P}_inside", []), "RRM_noxf": (f"{P}_noxf", []),
}


def arm(name, prefix, flags):
    for s in ALL:
        run = f"{name}_s{s}"
        if (RUNS / run / "summary.json").exists():
            continue
        loss = [] if "listwise" in flags else ["--pointwise"]
        locked(run, ML, "-B", "-X", "utf8", "train_xm.py", "--versions", prefix, "--name", run, "--seed", s, "--inputs", prefix,
               *loss, "--epochs", 20, *[f for f in flags if f != "listwise"])


def main():
    check_stop()
    event("bm_start")
    for name in ("RM2023", "WM2023", *[f"RM2023f{k}" for k in range(4)]):
        if not (X / "cache" / f"{name}_seal.json").exists():
            locked("Cache_" + name, DL, "-B", "-X", "utf8", FVDIR / "xfit_cache.py", name, X / name, X / "cache", cwd=FVDIR)
    need("pool3M", "bm_pool.py")
    need("pool3Msem", "xin.py", "sem", "--base", "pool3M")
    need("pool3Msemkxm", "gmemb.py", "--base", "pool3Msem", "--fam", "K2023f", "--parts", "f4", "--out", "pool3Msemkxm")
    need("pool3Msemrmxm", "gmemb.py", "--base", "pool3Msem", "--fam", "RM2023f", "--parts", "f4", "--stride", 2, "--out", "pool3Msemrmxm")
    need(P, "mmerge.py", P, "pool3Msemkxm", "pool3Msemrmxm")
    for v in ("d0", "d1", "d2", "d3", "d23", "kmem", "nosem", "inside", "noxf"):
        need(f"{P}_{v}", "bm_ablate.py", v)
    if "--prep" in sys.argv:
        event("bm_prep_done"); return
    for name, (prefix, flags) in ARMS.items():
        arm(name, prefix, flags)
        event("bm_arm_done", arm=name)
    if not (AN / "bm.json").exists():
        cpu("bm_check.py")
    event("bm_queue_completed")


if __name__ == "__main__":
    main()
