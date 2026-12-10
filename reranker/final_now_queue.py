"""Seventh test look (pre-registered 12/10, user: "评估测试集"): FINAL_RRMnoW_s{2023,42,17} serially under the GPU lock, then
final_now.py report. A run that dies (this machine throws random native crashes) has its half-made folder moved to
rerank_v2/failed/ and is started again, at most 2 more times. Pause: create xfit/STOP_REQUESTED.
"""
import shutil
from datetime import datetime

from ex_queue import RUNS
from final_dedup import SEEDS
from kfit_queue import cpu
from xfit_queue import ML, event, locked

P = "pool3MsemkrmxmF_d3"


def main():
    event("now_test_start")
    for s in SEEDS:
        run = f"FINAL_RRMnoW_s{s}"
        for attempt in range(3):
            if (RUNS / run / "summary.json").exists():
                break
            if (RUNS / run).exists():
                dest = RUNS.parent / "failed" / f"{run}_crash_{datetime.now():%Y%m%d-%H%M%S}"
                shutil.move(str(RUNS / run), str(dest))
                print("moved", run, "->", dest, flush=True)
            try:
                locked(run, ML, "-B", "-X", "utf8", "train_xm.py", "--versions", P, "--name", run, "--seed", s, "--inputs", P,
                       "--pointwise", "--epochs", 20, "--final")
            except SystemExit as e:
                print("attempt", attempt + 1, "failed:", e, flush=True)
        assert (RUNS / run / "summary.json").exists(), run
    cpu("final_now.py", "report")
    event("now_test_completed")


if __name__ == "__main__":
    main()
