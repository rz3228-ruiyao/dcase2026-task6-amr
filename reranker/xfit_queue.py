"""Overnight queue for the cross-fitting experiment (pre-registered 11/29, shared notes). Serial; idempotent; resumable.

Steps (each GPU job through run_locked.py, i.e. the shared project GPU lock):
  0  folds.json: 4 folds by recording over detector cohort/train.txt (sorted vids, Random(62026)); per-fold train-qid files
  1  W2023f{k}, k = 0..3: detector train_v.py with the exact W2023 command except --train-qids (the other 3 folds),
     --out and --stop-file; then xfit_cache.py (cache_v.py replay incl. its val self-check) into RUN/xfit/cache
  2  pool3_xfit.py xW, then RR3xW_s{2023,42,17} (train.py c87c9113, RR3 recipe)
  3  R2023f{k}: the same with the exact R2023 command
  4  pool3_xfit.py xRW, then RR3xRW_s{2023,42,17}
  0b RR3sem4 / RR3nov (the 4 CLAP scalars alone / the 2 novelty scalars alone), 3 seeds each
  4b xin.py sem --base pool3xRW, then RR3xRWsem_s{2023,42,17}
  5  xfit_check.py (paired comparison with RR3)
Pause: create RUN/xfit/STOP_REQUESTED (this queue's own marker; train_v stops at its next checkpoint and resumes later).
Usage: xfit_queue.py [--smoke]   (--smoke: fold 0 of W only, 2 epochs, into RUN/xfit/smoke; then a 30-query pool and 1 RR epoch)
"""
import os
import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
FVDIR = HERE.parent / "detector"
ML = Path(os.environ.get("TASK6_ML_PYTHON", sys.executable))   # python.exe of the MLenv environment (re-ranker)
DL = Path(os.environ.get("TASK6_DL_PYTHON", sys.executable))   # python.exe of the dl_mid environment (detectors)
D = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
FV = D / "runs/full_version"
X = D / "runs/rerank_v2/xfit"
STOP = X / "STOP_REQUESTED"
FEAT = D / "assets/castella/m2d2025_f32_v1"
K, SEEDS = 4, (2023, 42, 17)
ARMS = {"W": ("G1", "audio_2s_1hz"), "R": ("G2R", "audio_1hz")}


def event(state, **kw):
    X.mkdir(parents=True, exist_ok=True)
    rec = dict(utc=datetime.now(timezone.utc).isoformat(), state=state, **kw)
    with (X / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def check_stop():
    if STOP.exists():
        event("paused"); raise SystemExit("xfit paused")


def locked(name, *cmd, cwd=HERE):
    check_stop()
    event("start", job=name)
    code = subprocess.call([str(ML), "-B", str(HERE / "run_locked.py"), name, "--", *map(str, cmd)], cwd=str(cwd))
    event("end", job=name, code=code)
    if code != 0:
        check_stop()
        raise SystemExit(f"{name} failed with {code}")


def folds():
    path = X / "folds.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    qids = (FV / "cohort/train.txt").read_text(encoding="utf8").splitlines()
    vid = lambda q: q.rsplit("_", 1)[0]
    vids = sorted({vid(q) for q in qids}); random.Random(62026).shuffle(vids)
    fold_of = {v: i % K for i, v in enumerate(vids)}
    (X / "folds").mkdir(parents=True, exist_ok=True)
    sizes = {}
    for k in range(K):
        train = [q for q in qids if fold_of[vid(q)] != k]
        (X / "folds" / f"train_f{k}.txt").write_text("\n".join(train) + "\n", encoding="utf8")
        sizes[k] = dict(train=len(train), heldout=len(qids) - len(train))
    import hashlib
    body = json.dumps(fold_of, sort_keys=True)
    obj = dict(k=K, rule="sorted vids of detector cohort/train.txt, Random(62026).shuffle, fold = position % 4",
               sizes=sizes, fold_of_vid=fold_of, sha256=hashlib.sha256(body.encode()).hexdigest())
    path.write_text(json.dumps(obj, indent=1), encoding="utf8")
    event("folds", sizes=sizes)
    return obj


def detector(arm, k, epochs=200, root=X):
    exp, audio = ARMS[arm]
    name = f"{arm}2023f{k}"
    out = root / name
    prog = out / "progress.json"
    done = prog.exists() and json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs
    if not done:
        cmd = [DL, "-B", "-X", "utf8", FVDIR / "train_v.py", "--exp", exp, "--seed", 2023, "--epochs", epochs,
               "--microbatch", 32, "--logical-batch", 32, "--eval-microbatch", 16, "--device", "cuda", "--fast-dn",
               "--batched-boundary", "--cache", "--calibration", "--checkpoint-every", 128, "--stop-file", STOP,
               "--out", out, "--audio-dir", FEAT / audio, "--text-dir", FEAT / "text", "--source", "own_wave_m2d2025_f32_v1",
               "--parent", D / "runs/full_combination/BiGRU_P1_2023/best.pth", "--allow-partial",
               "--train-qids", X / "folds" / f"train_f{k}.txt", "--val-qids", FV / "cohort/val.txt",
               "--receipts", D / "manifests/m2d2025_f32_v1/castella", "--variant", "R1"]
        if (out / "last.pth").exists():
            cmd.append("--resume")
        locked(name, *cmd, cwd=FVDIR)
        check_stop()
        assert json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs, name
    cache = root / "cache"
    if not (cache / f"{name}_seal.json").exists():
        locked("Cache_" + name, DL, "-B", "-X", "utf8", FVDIR / "xfit_cache.py", name, out, cache, cwd=FVDIR)


def reranker(variant, epochs=20, seeds=SEEDS, tag=""):
    for s in seeds:
        run = f"RR3{variant}{tag}_s{s}"
        if (D / "runs/rerank_v2/runs" / run / "summary.json").exists():
            continue
        locked(run, ML, "-B", "-X", "utf8", "train.py", "--name", run, "--seed", s, "--inputs", f"pool3{variant}{tag}",
               "--pointwise", "--epochs", epochs)


def pool(variant, *extra):
    check_stop()
    event("start", job=f"pool3{variant}")
    subprocess.run([str(ML), "-B", "-X", "utf8", "pool3_xfit.py", variant, *extra], cwd=str(HERE), check=True)
    event("end", job=f"pool3{variant}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    check_stop()
    folds()
    if a.smoke:
        root = X / "smoke"
        detector("W", 0, epochs=2, root=root)
        # smoke pool: fold 0 natives for every fold (only checks the plumbing), 30 queries, one RR epoch
        for k in range(1, K):
            src = root / "cache" / "W2023f0_train_native.jsonl"; dst = root / "cache" / f"W2023f{k}_train_native.jsonl"
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
        pool("xW", "--cache", str(root / "cache"), "--limit", "30", "--tag", "smoke")
        reranker("xW", epochs=1, seeds=(2023,), tag="smoke")
        event("smoke_done"); return
    reranker("sem4"); reranker("nov")       # which of the 6 CLAP / novelty scalars carry RR3sem (pool3sem4 / pool3nov)
    for k in range(K):
        detector("W", k)
    pool("xW"); reranker("xW")
    for k in range(K):
        detector("R", k)
    pool("xRW"); reranker("xRW")
    if not (D / "runs/rerank_v2/inputs/pool3xRWsem_test.pt").exists():
        subprocess.run([str(ML), "-B", "-X", "utf8", "xin.py", "sem", "--base", "pool3xRW"], cwd=str(HERE), check=True)
    reranker("xRWsem")
    subprocess.run([str(ML), "-B", "-X", "utf8", "xfit_check.py"], cwd=str(HERE), check=True)
    event("queue_completed")


if __name__ == "__main__":
    main()
