"""Run one full-version job under the shared project GPU lock (same mutex as gpu_job.py)."""
from datetime import datetime
import json
import os
import socket
import subprocess
import sys
import time

from fv_common import TASK, ROOT, RUN, STOP
sys.path.insert(0, str(TASK))
from gpu_job import LOCK, now, gpu_sample  # shared mutex directory and helpers; no side effects on import


def main():
    name, command = sys.argv[1], sys.argv[2:]
    if command[:1] == ["--"]:
        command = command[1:]
    if STOP.exists():
        raise SystemExit("full_version stopped")
    log_dir = RUN / "joblog"
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    events, output = log_dir / (prefix + ".jsonl"), log_dir / (prefix + ".log")

    def record(status, **fields):
        line = dict(utc=now(), host=socket.gethostname(), pid=os.getpid(), job=name, status=status, **fields)
        with events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    record("waiting", command=command, cwd=os.getcwd(), output=str(output))
    while True:
        if STOP.exists():
            record("cancelled")
            return 2
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            time.sleep(2)
    owner, token = LOCK / "owner.txt", f"task6-full {os.getpid()} {prefix}"
    env = os.environ.copy()
    for key, folder in {"HF_HOME": "cache/huggingface", "TORCH_HOME": "cache/torch", "TRITON_CACHE_DIR": "cache/triton",
                        "CUDA_CACHE_PATH": "cache/cuda", "PIP_CACHE_DIR": "cache/pip", "TEMP": "tmp", "TMP": "tmp"}.items():
        env[key] = str(ROOT / folder)
    env["PYTHONUNBUFFERED"] = env["PYTHONUTF8"] = "1"
    try:
        owner.write_text(token, encoding="utf-8")
        with output.open("xb") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            record("running", child_pid=proc.pid)
            peak = 0
            try:
                while True:
                    try:
                        sample = gpu_sample()
                        peak = max(peak, sample.get("used_mib", 0))
                        record("gpu_sample", child_pid=proc.pid, **sample)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        record("gpu_sample_unavailable", error=str(exc))
                    try:
                        code = proc.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                raise
        record("finished" if code == 0 else "failed", exit_code=code, sampled_card_peak_mib=peak)
        return code
    finally:
        if owner.is_file() and owner.read_text(encoding="utf-8") == token:
            owner.unlink()
            LOCK.rmdir()


if __name__ == "__main__":
    sys.exit(main())
