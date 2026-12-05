"""Paths and helpers for the quick-screen study (seed 2023, BiMamba, matched 1,100/338)."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
RUN = ROOT / "runs/quick_screen"
OLD = ROOT / "runs/single_session"
COHORT = OLD / "castella_matched_v1"
FEAT = ROOT / "assets/castella/m2d2025_f32_v1"
RAW = ROOT / "raw/castella"
LABELS = ROOT / "manifests/official_35fcbaf"
PARENT = OLD / "formal2023_P1/best.pth"
PARENT_SHA = "1d4a77dae2bef7650ec9f3dea81eb824abe25c1bdeac5f348e3f48e6bb438b91"
STOP = HERE / "STOP_REQUESTED"
PY = sys.executable
for extra in (TASK / "runner", TASK / "kaist_recipe"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def read(path):
    return json.loads(Path(path).read_bytes())


def load(path):
    path = Path(path)
    return read(path) if path.is_file() else {}


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def event(state, **fields):
    rec = dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), state=state, **fields)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save(RUN / "current.json", rec)
    return rec


def gpu(name, *command):
    subprocess.run([PY, "-B", str(HERE / "gpu_run.py"), name, "--", *map(str, command)], check=True)


def cohort(split):
    return (COHORT / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines()


def recordings(split):
    return [json.loads(line)["vid"] for line in (COHORT / f"{split}_audio.jsonl").read_text(encoding="utf8").splitlines()]
