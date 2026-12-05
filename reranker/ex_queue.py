"""BiGRU vs BiMamba for every one of our own detector routes in the final system RR3krx (pre-registered 11/30, shared notes
"每一路检测器比 BiGRU / BiMamba"; user: "按三路做"). Serial; idempotent; resumable. Validation only. Pause: create xfit/STOP_REQUESTED.

The BiMamba detectors use the exact command of their BiGRU counterpart (detector train_v.py, seed 2023, 200 epochs, same inputs,
train / val lists) with the two encoder-specific settings swapped exactly as detector full_queue.train does for model "BiMamba":
parent formal2023_P1 (1d4a77da, fv_common.PARENTS["BiMamba"]) and --triton instead of --variant R1 with the BiGRU parent.
  P1 cW  WM2023 (exp G1, audio_2s_1hz, detector cohort train) -> cache; swap.py W -> pool3cW; xin.py sem; gmemb K2023f (stride 1)
         and R2023f (stride 2); mmerge -> pool3cWsemkrxm; RR3krxcW x 12 seeds (train_xm.py, RR3krx recipe); rx_check.py cW
  P2 cR  RM2023 (exp G2R, audio_1hz) -> the same with route R -> pool3cRsemkrxm; RR3krxcR x 12; rx_check.py cR
  P3 mR  RM2023f0-3 (exp G2R, xfit/folds/train_f{k}.txt) -> caches; gmem.py --fam RM2023f --stride 2 -> pool3semrmxm;
         mmerge pool3semkrmxm = pool3semkxm + pool3semrmxm; RR3krmx x 12; rx_check.py mR
Budget: 10 h from this queue's first start (xfit/ex_start.json); a phase is skipped (event "skipped_budget") when the time left is
below its estimate (P1 1.0 h, P2 1.5 h, P3 4.0 h).
"""
import json
from datetime import datetime, timedelta, timezone

from dmrep import NEW, OLD
from kfit_queue import PARENT, cpu
from xfit_queue import D, DL, FEAT, FV, FVDIR, ML, STOP, X, check_stop, event, locked

RUNS = D / "runs/rerank_v2/runs"
INP = D / "runs/rerank_v2/inputs"
AN = D / "runs/rerank_v2/analysis"
EST = {"P1": 1.0, "P2": 1.5, "P3": 4.0}
ALL = OLD + NEW
EXP = {"W": ("G1", "audio_2s_1hz"), "R": ("G2R", "audio_1hz")}


def deadline():
    p = X / "ex_start.json"
    if not p.exists():
        p.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat())), encoding="utf8")
    return datetime.fromisoformat(json.loads(p.read_text(encoding="utf8"))["utc"]) + timedelta(hours=10)


def room(phase):
    left = (deadline() - datetime.now(timezone.utc)) / timedelta(hours=1)
    if left < EST[phase]:
        event("skipped_budget", phase=phase, hours_left=round(left, 2)); return False
    event("phase_start", phase=phase, hours_left=round(left, 2)); return True


def mdetector(name, route, train_qids, epochs=200, root=X):
    exp, audio = EXP[route]
    out = root / name
    prog = out / "progress.json"
    done = prog.exists() and json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs
    if not done:
        cmd = [DL, "-B", "-X", "utf8", FVDIR / "train_v.py", "--exp", exp, "--seed", 2023, "--epochs", epochs,
               "--microbatch", 32, "--logical-batch", 32, "--eval-microbatch", 16, "--device", "cuda", "--fast-dn",
               "--batched-boundary", "--cache", "--calibration", "--checkpoint-every", 128, "--stop-file", STOP,
               "--out", out, "--audio-dir", FEAT / audio, "--text-dir", FEAT / "text", "--source", "own_wave_m2d2025_f32_v1",
               "--parent", PARENT, "--allow-partial", "--train-qids", train_qids, "--val-qids", FV / "cohort/val.txt",
               "--receipts", D / "manifests/m2d2025_f32_v1/castella", "--triton"]
        if (out / "last.pth").exists():
            cmd.append("--resume")
        locked(name, *cmd, cwd=FVDIR)
        check_stop()
        assert json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs, name
    cache = root / "cache"
    if not (cache / f"{name}_seal.json").exists():
        locked("Cache_" + name, DL, "-B", "-X", "utf8", FVDIR / "xfit_cache.py", name, out, cache, cwd=FVDIR)


def arm(name, prefix):
    for s in ALL:
        run = f"{name}_s{s}"
        if (RUNS / run / "summary.json").exists():
            continue
        locked(run, ML, "-B", "-X", "utf8", "train_xm.py", "--versions", prefix, "--name", run, "--seed", s, "--inputs", prefix,
               "--pointwise", "--epochs", 20)


def need(manifest, *cmd):
    if not (INP / f"{manifest}_manifest.json").exists():
        cpu(*cmd)


def candidate_phase(route):
    det, p = f"{route}M2023", f"pool3c{route}"
    mdetector(det, route, FV / "cohort/train.txt")
    need(p, "swap.py", "--route", route, "--det", det, "--cache", X / "cache", "--out", p)
    need(f"{p}sem", "xin.py", "sem", "--base", p)
    need(f"{p}semkxm", "gmemb.py", "--base", f"{p}sem", "--fam", "K2023f", "--parts", "f4", "--out", f"{p}semkxm")
    need(f"{p}semrxm", "gmemb.py", "--base", f"{p}sem", "--fam", "R2023f", "--parts", "f4", "--stride", 2, "--out", f"{p}semrxm")
    need(f"{p}semkrxm", "mmerge.py", f"{p}semkrxm", f"{p}semkxm", f"{p}semrxm")
    arm(f"RR3krxc{route}", f"{p}semkrxm")
    if not (AN / f"ex_c{route}.json").exists():
        cpu("rx_check.py", f"c{route}")
    event(f"ex_c{route}_done")


def main():
    check_stop()
    for r in ("RR3krx",):
        assert all((RUNS / f"{r}_s{s}" / "summary.json").exists() for s in ALL), r
    if room("P1"):
        candidate_phase("W")
    if room("P2"):
        candidate_phase("R")
    if room("P3"):
        for k in range(4):
            mdetector(f"RM2023f{k}", "R", X / "folds" / f"train_f{k}.txt")
        need("pool3semrmxm", "gmem.py", "--fam", "RM2023f", "--parts", "f4", "--stride", 2, "--out", "pool3semrmxm")
        need("pool3semkrmxm", "mmerge.py", "pool3semkrmxm", "pool3semkxm", "pool3semrmxm")
        arm("RR3krmx", "pool3semkrmxm")
        if not (AN / "ex_mR.json").exists():
            cpu("rx_check.py", "mR")
        event("ex_mR_done")
    event("ex_queue_completed")


if __name__ == "__main__":
    main()
