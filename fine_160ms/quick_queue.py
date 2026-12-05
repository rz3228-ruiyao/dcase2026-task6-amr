"""Serial quick-screen controller. Every stage is idempotent; STOP_REQUESTED pauses at the next boundary."""
import subprocess
import sys
import time
from pathlib import Path

from common import HERE, TASK, ROOT, RUN, OLD, COHORT, PARENT, PARENT_SHA, STOP, PY, read, load, save, event, gpu
SCORE_PY = Path(PY).parent.parent / "MLenv/python.exe"
REFERENCE = {"A0": OLD / "formal2023_G1", "A1": OLD / "formal2023_G2R", "A2": OLD / "formal2023_W2"}


def detector_args(name, exp, variant=None):
    out = RUN / name
    args = ["--exp", exp, "--seed", 2023, "--epochs", 200, "--microbatch", 32, "--logical-batch", 32, "--device", "cuda",
            "--fast-dn", "--batched-boundary", "--checkpoint-every", 128, "--stop-file", STOP, "--out", out, "--triton",
            "--parent", PARENT, "--allow-partial", "--cache", "--eval-microbatch", 16,
            "--train-qids", COHORT / "train.txt", "--val-qids", COHORT / "val.txt", "--calibration",
            "--receipts", ROOT / "manifests/m2d2025_f32_v1/castella", "--source", "same_waveform_fixed35fcbaf"]
    if variant:
        args += ["--variant", variant]
    if (out / "last.pth").is_file():
        args.append("--resume")
    return out, args


def train(name, exp, variant=None):
    out, args = detector_args(name, exp, variant)
    if load(out / "progress.json").get("completed_epochs") == 200:
        return out
    gpu(name, PY, "-B", "-X", "utf8", HERE / "train_arm.py", *args)
    if STOP.exists():
        return None
    assert load(out / "progress.json")["completed_epochs"] == 200
    assert read(out / "config.json")["parent_sha"] == PARENT_SHA
    return out


def summarize(arm, folder, reference=None):
    subprocess.run([str(SCORE_PY), "-B", "-X", "utf8", str(HERE / "summarize.py"), arm, str(folder),
                    *([str(reference)] if reference else [])], check=True)


def step(name, operation):
    if STOP.exists():
        return False
    if load(RUN / "done" / f"{name}.json"):
        return True
    event("started", job=name)
    for attempt in range(1, 4):
        try:
            result = operation()
            break
        except subprocess.CalledProcessError as exc:
            event("worker_exit", job=name, attempt=attempt, code=exc.returncode)
            if STOP.exists() or attempt == 3:
                if STOP.exists():
                    event("paused", job=name)
                    return False
                raise
            time.sleep(3)
    if STOP.exists():
        event("paused", job=name)
        return False
    save(RUN / "done" / f"{name}.json", dict(job=name, result=str(result) if result is not None else None))
    event("completed", job=name)
    return True


def reference_arms():
    for arm, folder in REFERENCE.items():
        summarize(arm + "_reference", folder)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if STOP.exists():
        raise SystemExit("quick_screen paused")
    stages = [
        ("reference_A0_A1_A2", reference_arms),
        ("A0_repro", lambda: train("A0_repro", "G1")),
        ("A0_repro_summary", lambda: summarize("A0_repro", RUN / "A0_repro", REFERENCE["A0"])),
    ]
    sys.path.insert(0, str(HERE))
    import quick_stages  # later stages; absent until built
    stages += quick_stages.stages() if hasattr(quick_stages, "stages") else []
    for name, op in stages:
        if not step(name, op):
            return
    event("queue_completed")


if __name__ == "__main__":
    main()
