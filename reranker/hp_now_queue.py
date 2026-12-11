"""The proposal's re-ranker hyper-parameters on the final system (pre-registered 12/10, shared notes "proposal 超参数在最终系统上
重测"). Validation only; resumable; pause: create xfit/STOP_REQUESTED.
hp_now.py builds now_{w1,w4,m2d,both}; arms NOW_<v>_s{12 seeds}: w1 / w4 / m2d / both (inputs), d64 / d256 (--d), l2 (--layers 2)
on pool3Msemkrmxm_d3; each vs RRM_noW -> analysis/hp_now.json. Rule: change a setting only if an arm is better (>= +3 and
>= 8/12 up; then ask the user); otherwise keep detector memory, w = 2, d = 128, 1 layer.
"""
import json

from audit_queue import ALL, AN, D3, arm_row, job, run_jobs
from ex_queue import INP
from kfit_queue import cpu
from xfit_queue import check_stop, event

ARMS = {"w1": ("now_w1", []), "w4": ("now_w4", []), "m2d": ("now_m2d", []), "both": ("now_both", []),
        "d64": (D3, ["--d", "64"]), "d256": (D3, ["--d", "256"]), "l2": (D3, ["--layers", "2"])}


def main():
    check_stop()
    event("hp_now_start")
    if not all((INP / f"now_{v}_manifest.json").exists() for v in ("w1", "w4", "m2d", "both")):
        cpu("hp_now.py")
    run_jobs("hpnow", [job(f"NOW_{t}_s{s}", p, s, f) for t, (p, f) in ARMS.items() for s in ALL])
    rows = {t: arm_row(f"NOW_{t}") for t in ARMS}
    for r in rows.values():
        r["decision"] = "better: ask the user" if r["better"] else "keep the current setting"
    (AN / "hp_now.json").write_text(json.dumps(dict(reference="RRM_noW", seeds=list(ALL), arms=rows), indent=1), encoding="utf8")
    event("hp_now_done", **{t: r["decision"] for t, r in rows.items()})


if __name__ == "__main__":
    main()
