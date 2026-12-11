"""Outside-segment range on the final system (pre-registered 12/10, shared notes "外部段读多远"). Validation only. Resumable;
pause: create xfit/STOP_REQUESTED.
outer_hp.py builds now_{o5,o20,noout} (self-check: range 10 reproduces the final input); re-ranker arms NOW_<v>_s{12 seeds}
(train_xm.py --pointwise --epochs 20, 4 at a time via par_run.py); each compared with RRM_noW -> analysis/outer.json.
Rule: o5 / o20 replace 10 s only if better (>= +3 and >= 8/12 up; then ask the user); noout is also the ablation of the outside segment.
"""
import json
import subprocess

from audit_queue import ALL, AN, RUNS, arm_row, job, run_jobs
from ex_queue import INP
from xfit_queue import HERE, ML, check_stop, event

ARMS = ("o5", "o20", "noout")


def main():
    check_stop()
    event("outer_start")
    if not all((INP / f"now_{v}_manifest.json").exists() for v in ARMS):
        subprocess.run([str(ML), "-B", "-X", "utf8", "outer_hp.py", *ARMS], cwd=HERE, check=True)
    run_jobs("outer", [job(f"NOW_{v}_s{s}", f"now_{v}", s) for v in ARMS for s in ALL])
    rows = {v: arm_row(f"NOW_{v}") for v in ARMS}
    for v in ("o5", "o20"):
        rows[v]["decision"] = "better than 10 s: ask the user" if rows[v]["better"] else "keep 10 s"
    rows["noout"]["decision"] = ("outside segment useful" if rows["noout"]["worse"] else
                                 "removing it helps: ask the user" if rows["noout"]["better"] else "not measurable; kept by design")
    out = dict(reference="RRM_noW (outside range 10 s)", seeds=list(ALL), arms=rows)
    (AN / "outer.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    event("outer_done", **{v: rows[v]["decision"] for v in ARMS})


if __name__ == "__main__":
    main()
