"""Queue for cross-fitting the KAIST recipe itself (pre-registered 11/29, shared notes). Serial; idempotent; resumable.

Steps (every GPU job through run_locked.py):
  1  K2023f{k}, k = 0..3: detector train_v.py, exp G1 (1 s window, audio_1hz), BiMamba (--triton, no --variant), parent
     runs/single_session/formal2023_P1/best.pth (1d4a77da), seed 2023, 200 epochs, train = xfit/folds/train_f{k}.txt,
     val = detector cohort/val.txt; then xfit_cache.py (cache_v.py replay incl. its val self-check) into xfit/cache
  2  kmem.py (fold pools), RR3kxm / RR3kxmin x 6 seeds (train_xm.py, 4-version mean), k_check.py
  3  K2023 (full train, cohort/train.txt) + cache, kmem.py --full, RR3kwm x 6 (train.py), k_check.py again
Pause: create xfit/STOP_REQUESTED (train_v stops at its next checkpoint and resumes with --resume).
Usage: kfit_queue.py [--smoke]   (--smoke: fold 0 only, 2 epochs, into xfit/ksmoke, plus its cache; nothing else)
"""
import argparse
import json
import subprocess
from pathlib import Path

from xfit_queue import DL, D, FEAT, FV, FVDIR, HERE, ML, STOP, X, check_stop, event, locked

PARENT = D / "runs/single_session/formal2023_P1/best.pth"
SEEDS = (2023, 42, 17, 7, 99, 123)


def kdetector(name, train_qids, epochs=200, root=X):
    out = root / name
    prog = out / "progress.json"
    done = prog.exists() and json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs
    if not done:
        cmd = [DL, "-B", "-X", "utf8", FVDIR / "train_v.py", "--exp", "G1", "--seed", 2023, "--epochs", epochs,
               "--microbatch", 32, "--logical-batch", 32, "--eval-microbatch", 16, "--device", "cuda", "--fast-dn",
               "--batched-boundary", "--triton", "--cache", "--calibration", "--checkpoint-every", 128, "--stop-file", STOP,
               "--out", out, "--audio-dir", FEAT / "audio_1hz", "--text-dir", FEAT / "text", "--source", "own_wave_m2d2025_f32_v1",
               "--parent", PARENT, "--allow-partial", "--train-qids", train_qids, "--val-qids", FV / "cohort/val.txt",
               "--receipts", D / "manifests/m2d2025_f32_v1/castella"]
        if (out / "last.pth").exists():
            cmd.append("--resume")
        locked(name, *cmd, cwd=FVDIR)
        check_stop()
        assert json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs, name
    cache = root / "cache"
    if not (cache / f"{name}_seal.json").exists():
        locked("Cache_" + name, DL, "-B", "-X", "utf8", FVDIR / "xfit_cache.py", name, out, cache, cwd=FVDIR)


def cpu(*a):
    check_stop()
    subprocess.run([str(ML), "-B", "-X", "utf8", *map(str, a)], cwd=str(HERE), check=True)


def rerankers(arm, script):
    for s in SEEDS:
        run = f"RR3{arm}_s{s}"
        if (D / "runs/rerank_v2/runs" / run / "summary.json").exists():
            continue
        extra = ["--versions", "pool3semkxm"] if script == "train_xm.py" else []
        locked(run, ML, "-B", "-X", "utf8", script, *extra, "--name", run, "--seed", s, "--inputs", f"pool3sem{arm}",
               "--pointwise", "--epochs", 20)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    check_stop()
    if a.smoke:
        kdetector("K2023f0", X / "folds" / "train_f0.txt", epochs=2, root=X / "ksmoke")
        event("ksmoke_done"); return
    for k in range(4):
        kdetector(f"K2023f{k}", X / "folds" / f"train_f{k}.txt")
    if not (D / "runs/rerank_v2/inputs/kmem_manifest.json").exists():
        cpu("kmem.py")
    rerankers("kxm", "train_xm.py"); rerankers("kxmin", "train_xm.py")
    cpu("k_check.py"); event("k_folds_compared")
    kdetector("K2023", FV / "cohort/train.txt")
    if not (D / "runs/rerank_v2/inputs/kmem_full_manifest.json").exists():
        cpu("kmem.py", "--full")
    rerankers("kwm", "train.py")
    cpu("k_check.py"); event("kfit_queue_completed")


if __name__ == "__main__":
    main()
