"""Paths and helpers for the full version (long/short windows on our own M2D features, full 2,182 / 352 / 1,347)."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
_ORIGINAL_ROOT = "d:/dcase2026_task6"


def rebase(p):
    """Paths stored in run configs are absolute paths under the original root; map them onto ROOT (identity there)."""
    s = str(p).replace("\\", "/")
    return str(ROOT / s[len(_ORIGINAL_ROOT):].lstrip("/")) if s.lower().startswith(_ORIGINAL_ROOT) else p
RUN = ROOT / "runs/full_version"
FC = ROOT / "runs/full_combination"
OLD = ROOT / "runs/single_session"
INPUTS = FC / "inputs"                       # frozen label-free metadata (official order)
FEAT = ROOT / "assets/castella/m2d2025_f32_v1"
RECEIPTS = ROOT / "manifests/m2d2025_f32_v1/castella"
RAW = ROOT / "raw/castella"
LABELS = ROOT / "manifests/official_35fcbaf"
STOP = HERE / "STOP_REQUESTED"
PY = sys.executable
SCORE_PY = Path(PY).parent.parent / "MLenv/python.exe"
CLAPENV = TASK.parent / "direction1/cache/clapenv/Scripts/python.exe"
GRIDS = ("audio_1hz", "audio_2hz_odd", "audio_2s_1hz")
PARENTS = {"BiGRU": FC / "BiGRU_P1_2023/best.pth", "BiMamba": OLD / "formal2023_P1/best.pth"}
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


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x.strip()]


def event(state, **fields):
    rec = dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), state=state, **fields)
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save(RUN / "current.json", rec)
    return rec


def gpu(name, *command):
    """Same GPU mutex as every Task 6 job; logs under RUN/joblog; honours this study's STOP file."""
    subprocess.run([PY, "-B", str(HERE / "gpu_run_v.py"), name, "--", *map(str, command)], check=True)


def cohort(split):
    return (RUN / "cohort" / f"{split}.txt").read_text(encoding="utf8").splitlines()
