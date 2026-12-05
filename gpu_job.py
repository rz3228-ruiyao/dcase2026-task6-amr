"""Run one foreground Task 6 job under the shared project GPU lock."""
import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "dcase2025_task1/shared/GPU_BUSY"


def now():
    return datetime.now(timezone.utc).isoformat()


def alive(pid):
    # A process handle is needed on Windows: os.kill(pid, 0) is unsafe there.
    if os.name == "nt":
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            return kernel.WaitForSingleObject(handle, 0) == 258
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def earlier_waiter(log_dir, ticket):
    for file in log_dir.glob("*.jsonl"):
        try:
            events = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError):
            continue
        if not events or events[-1]["status"] != "waiting":
            continue
        first = events[0]
        if (first["utc"], first["pid"]) < ticket and alive(first["pid"]):
            return True
    return False


def gpu_sample():
    proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8)
    if proc.returncode:
        return {"error": proc.stderr.strip()}
    name, used, total, utilization = proc.stdout.strip().splitlines()[0].split(", ")
    return dict(name=name, used_mib=int(used), total_mib=int(total), utilization_pct=int(utilization))


def main():
    parser = argparse.ArgumentParser(__doc__)
    session = parser.add_mutually_exclusive_group()
    session.add_argument("--single-session", action="store_true")
    session.add_argument("--full-combination", action="store_true")
    parser.add_argument("--name", required=True)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6")))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    control = Path(__file__).resolve().parent
    if args.single_session:
        control = control / "kaist_recipe"
    elif args.full_combination:
        control = control / "全量组合训练"
    stop_file = control / "STOP_REQUESTED"
    deadline_plan = control / "限时方案.json"
    save_at = None
    force_at = None
    if args.single_session and deadline_plan.is_file():
        budget = json.loads(deadline_plan.read_bytes())
        save_at = datetime.fromisoformat(budget["save_at"]).timestamp()
        force_at = datetime.fromisoformat(budget["force_release_at"]).timestamp()
        if time.time() >= save_at:
            raise SystemExit("The authorized GPU allocation has closed")
    if stop_file.exists():
        raise SystemExit("DCASE Task 6 stopped by user")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("provide the training command after --")
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("use a short experiment name")
    if args.single_session and save_at is not None and args.name=="formal2023_G2I" and budget.get("historical_recovery_before")==args.name:
        # The first formal arm is already running. Service the historical replay
        # at its natural boundary, using a separately timed ticket from this controller.
        recovery=control/"joint_history.py"
        native_python=command[0]
        pair=args.root/"runs/single_session/budget_20261122_0948/joint_fusion"
        if (pair/"archived_2hz_recovery/G2R/cpu/receipt.json").is_file() and not (pair/"val/comparisons/G2R_vs_G2I_complete.json").is_file():
            completed=subprocess.run([sys.executable,"-B",__file__,"--single-session","--root",str(args.root),
                "--name","History2HzArchived","--",native_python,"-B","-X","utf8",str(recovery),"cuda"])
            if completed.returncode==0:
                subprocess.run([native_python,"-B","-X","utf8","-c",
                    "import sys;sys.path.insert(0,sys.argv[1]);import joint_queue as j;"
                    "j.comparison('G2R','G2I',['orange']);j.comparison('G2I','G1',['orange'])",str(control)])
    if args.single_session and save_at is not None and args.name in budget.get("verified_slot_retry",{}):
        action=budget["verified_slot_retry"][args.name]
        subprocess.run([command[0],"-B","-X","utf8",str(control/"recover_slots.py"),action])
        if stop_file.exists() or time.time()>=save_at:
            return 2
    log_dir = args.root / ("runs/single_session/joblog" if args.single_session else "runs/joblog")
    if args.full_combination:
        log_dir = args.root / "runs/full_combination/joblog"
    log_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.name}-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}"
    events = log_dir / (prefix + ".jsonl")
    output = log_dir / (prefix + ".log")
    def record(status, **fields):
        line = dict(utc=now(), host=socket.gethostname(), pid=os.getpid(), job=args.name,
                    status=status, **fields)
        with events.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line
    waiting = record("waiting", command=command, cwd=os.getcwd(), output=str(output))
    ticket = (waiting["utc"], waiting["pid"])
    while True:
        if save_at is not None and time.time() >= save_at:
            record("cancelled",reason="GPU allocation closing")
            return 2
        if args.single_session and (control / ("HOLD_" + args.name)).is_file():
            record("cancelled", reason="Stage deferred before GPU acquisition")
            return 2
        if stop_file.exists():
            record("cancelled")
            return 2
        if earlier_waiter(log_dir, ticket):
            time.sleep(1)
            continue
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            time.sleep(1)
    owner = LOCK / "owner.txt"
    token = f"task6 {os.getpid()} {prefix}"
    env = os.environ.copy()
    for key, folder in {"HF_HOME": "cache/huggingface", "TORCH_HOME": "cache/torch",
                        "TRITON_CACHE_DIR": "cache/triton", "CUDA_CACHE_PATH": "cache/cuda",
                        "PIP_CACHE_DIR": "cache/pip", "CONDA_PKGS_DIRS": "cache/conda_pkgs",
                        "TEMP": "tmp", "TMP": "tmp"}.items():
        env[key] = str(args.root / folder)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    try:
        owner.write_text(token, encoding="utf-8")
        with output.open("xb") as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            record("running", child_pid=proc.pid)
            try:
                peak = 0
                while True:
                    if save_at is not None and time.time() >= save_at and not stop_file.exists():
                        stop_file.write_text("Checkpoint and release at the end of the authorized window.\n",encoding="utf8")
                    if force_at is not None and time.time() >= force_at and proc.poll() is None:
                        proc.terminate()
                        record("deadline_release",child_pid=proc.pid)
                    try:
                        sample = gpu_sample()
                        peak = max(peak, sample.get("used_mib", 0))
                        record("gpu_sample", child_pid=proc.pid, **sample)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        record("gpu_sample_unavailable", error=str(exc))
                    try:
                        code = proc.wait(timeout=5)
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
    except BaseException as exc:
        record("interrupted", error=str(exc))
        raise
    finally:
        if owner.is_file() and owner.read_text(encoding="utf-8") == token:
            owner.unlink()
            LOCK.rmdir()


if __name__ == "__main__":
    sys.exit(main())
