"""Run several independent jobs at the same time (meant to be started through run_locked.py, which holds the shared GPU lock
for the whole batch). User, 12/10: "改成并行".

Usage: par_run.py JOBS.json      JOBS.json = [{"name": ..., "cmd": [...], "cwd": ...}, ...]
Each job writes rerank_v2/joblog/<name>-<time>.log exactly like run_locked.py; exit code = 0 only if every job exited 0.
Jobs start STAGGER seconds apart. A job is started again (at most RETRIES times) when it died of a crash, not of its own
error: a DLL-load failure in its log (WinError 1114/1455), or a native crash exit code (access violation, fail-fast, heap
corruption, illegal instruction). This machine (i9-13900KF) throws such crashes at random modules under load; the re-ranker
runs are byte-reproducible per seed (analysis/win_parallel.done), so a rerun gives the same result. Before a rerun the half-made
run folder rerank_v2/runs/<--name> is moved to rerank_v2/failed/ (never deleted). Also retried: a re-ranker job (--name)
that failed before creating its run folder, i.e. while Python / torch was still importing; nothing was written yet (seen
12/10: random type errors inside torch's and scipy's import machinery). Any other failure is final.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from common import RUN   # DCASE_ROOT/runs/rerank_v2 (started from reranker/)
STAGGER, RETRIES, BACKOFF = 5, 2, 15
DLL_FAIL = ("WinError 1114", "WinError 1455")
NATIVE = {0xC0000005, 0xC0000409, 0xC0000374, 0xC000001D}


def died_before_start(j):
    cmd = j["cmd"]
    return "--name" in cmd and not (RUN / "runs" / cmd[cmd.index("--name") + 1]).exists()


def crashed(code, log, j=None):
    return (code & 0xFFFFFFFF) in NATIVE or dll_failure(log) or (j is not None and died_before_start(j))


def park(j):
    cmd = j["cmd"]
    if "--name" not in cmd:
        return
    run = RUN / "runs" / cmd[cmd.index("--name") + 1]
    if run.exists():
        dest = RUN / "failed" / f"{run.name}_crash_{datetime.now():%Y%m%d-%H%M%S}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run), str(dest))
        print(j["name"], "moved", run, "->", dest, flush=True)


def start(j):
    log = RUN / "joblog" / f"{j['name']}-{datetime.now():%Y%m%d-%H%M%S}.log"
    f = log.open("xb")
    p = subprocess.Popen(j["cmd"], cwd=j.get("cwd"), stdout=f, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1"))
    return p, f, log


def dll_failure(log):
    text = log.read_text(encoding="utf8", errors="replace")
    return "Error loading" in text and any(s in text for s in DLL_FAIL)


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    procs = []
    for k, j in enumerate(jobs):
        if k:
            time.sleep(STAGGER)
        procs.append((j, *start(j)))
    bad = 0
    for j, p, f, log in procs:
        tries = 0
        while True:
            code = p.wait()
            f.close()
            print(j["name"], "exit", code, "log", log, flush=True)
            if code == 0 or tries >= RETRIES or not crashed(code, log, j):
                break
            tries += 1
            print(j["name"], f"crash (exit {code & 0xFFFFFFFF:#x}), retry {tries}/{RETRIES} in {BACKOFF}s", flush=True)
            time.sleep(BACKOFF)
            park(j)
            p, f, log = start(j)
        bad += code != 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
