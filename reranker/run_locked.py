"""Run one command under the shared project GPU lock, without the Task 6 STOP markers.

Same lock directory as gpu_job.py (experiments/dcase2025_task1/shared/GPU_BUSY), so jobs stay serial with the
other queues. This launcher does not read or write experiments/dcase2026_task6/STOP_REQUESTED or
全量组合训练/STOP_REQUESTED; its own pause marker is D:/DCASE2026_Task6/runs/rerank_v2/STOP_REQUESTED.
Usage: run_locked.py NAME -- python train.py ...
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LOCK = Path(__file__).resolve().parents[2] / "dcase2025_task1/shared/GPU_BUSY"
RUN = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/runs/rerank_v2")


def main():
    name, sep, *command = sys.argv[1:]
    assert sep == "--" and command, __doc__
    (RUN / "joblog").mkdir(parents=True, exist_ok=True)
    log = RUN / "joblog" / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.log"
    while True:
        if (RUN / "STOP_REQUESTED").exists():
            raise SystemExit("rerank_v2 paused")
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            time.sleep(2)
    owner, token = LOCK / "owner.txt", f"task6 rerank {os.getpid()} {name}"
    try:
        owner.write_text(token, encoding="utf-8")
        with log.open("xb") as f:
            code = subprocess.call(command, stdout=f, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1"))
    finally:
        if owner.is_file() and owner.read_text(encoding="utf-8") == token:
            owner.unlink()
            LOCK.rmdir()
    print(name, "exit", code, "log", log)
    return code


if __name__ == "__main__":
    sys.exit(main())
