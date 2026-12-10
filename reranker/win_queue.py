"""Detector-window study (pre-registered 12/10, shared notes "检测器窗口的逐步加入实验"). Serial; idempotent; resumable.
Validation only: nothing here trains a final model or reads the test labels. Pause: create xfit/STOP_REQUESTED.

  1 features: features/win_extract.py run H V F (GPU, clapenv), checked against the existing grids beforehand
  2 detectors HM2023 (0.5 s windows, 2 Hz, exp G2R), VM2023 (2 s, 2 Hz, G2R), FM2023 (4 s, 1 Hz, G1): the exact RM2023 /
    WM2023 command (detector train_v.py, BiMamba --triton, seed 2023, 200 epochs, parent formal2023_P1, cohort train / val)
    with only --audio-dir / --receipts changed; then xfit_cache.py into xfit/cache
  3 win_pool.py build -> poolX; xin.py sem; gmemb.py K2023f (stride 1) and RM2023f (stride 2); mmerge.py -> poolXsemkrmxm;
    win_pool.py check (filtered to the RRM sources it must equal pool3Msemkrmxm)
  4 forward selection over K R W H V F from "KAIST only", then the removal check (rules in the shared notes); every arm is
    train_xm.py --pointwise --epochs 20 on 12 seeds; arms that equal an existing run reuse it (none = RRM_noRW, R = RRM_noW,
    W = RRM_noR, RW = RRM)
  5 analysis/win.json: every arm, every step, the decision on the final system (the queue stops there)
Parallel (user, 12/10: "改成并行"): GPU work goes through run_locked.py -> par_run.py, so the shared GPU lock is held per batch
and the jobs of a batch run at the same time: the new detectors 2 + 1, their caches together, re-ranker runs PAR at a time
(all pending seeds of every arm of a selection step). Before the selection, VERIFYPAR_RRM_s{4 seeds} are re-trained in one
parallel batch and their val_scores.json must equal RRM_s*'s byte for byte.
Usage: win_queue.py [--prep]   (--prep: steps 1-3 and the parallel check only)
"""
import hashlib
import json
import sys

import numpy as np

from dmrep import NEW, OLD, paired, per
from ex_queue import AN, INP, RUNS, need
from kfit_queue import PARENT, cpu
from xfit_queue import D, DL, FV, FVDIR, HERE, ML, X, check_stop, event, locked
from win_pool import BASE, name_of

ALL = OLD + NEW
CLAP = FVDIR.parents[1] / "direction1/cache/clapenv/Scripts/python.exe"
FEATDIR = FVDIR.parent / "features"
WX = D / "assets/castella/winext"
WR = D / "manifests/winext/castella"
TEXT = D / "assets/castella/m2d2025_f32_v1/text"
NEWDET = {"HM2023": ("G2R", "H"), "VM2023": ("G2R", "V"), "FM2023": ("G1", "F")}
GRIDS = {"H": ("audio_1hz", "audio_2hz_odd"), "V": ("audio_1hz", "audio_2hz_odd"), "F": ("audio_1hz",)}
CANDS = "KRWHVF"
EXISTING = {"none": "RRM_noRW", "R": "RRM_noW", "W": "RRM_noR", "RW": "RRM"}
EXPECTED_FILES = 1494
PAR = 4
DET_BATCHES = (("HM2023", "FM2023"), ("VM2023",))


def batch(tag, jobs):
    """jobs: [(name, cmd list, cwd)]; runs them together under one hold of the GPU lock."""
    if not jobs:
        return
    folder = X / "par"; folder.mkdir(parents=True, exist_ok=True)
    spec = folder / f"{tag}.json"
    spec.write_text(json.dumps([dict(name=n, cmd=[str(c) for c in cmd], cwd=str(cwd)) for n, cmd, cwd in jobs], indent=1),
                    encoding="utf8")
    locked("Par_" + tag, ML, "-B", "par_run.py", spec)


def features():
    complete = all(len(list((WR / w / g).glob("*.json"))) == EXPECTED_FILES for w, gs in GRIDS.items() for g in gs)
    if not complete:
        locked("WinExtract_HVF", CLAP, "-B", "-X", "utf8", FEATDIR / "win_extract.py", "run", "H", "V", "F", cwd=FEATDIR)
    for w, gs in GRIDS.items():
        for g in gs:
            n = len(list((WR / w / g).glob("*.json")))
            assert n == EXPECTED_FILES, (w, g, n)


def trained(name, epochs=200):
    prog = X / name / "progress.json"
    return prog.exists() and json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs


def detector_job(name, epochs=200):
    exp, win = NEWDET[name]
    out = X / name
    cmd = [DL, "-B", "-X", "utf8", FVDIR / "train_v.py", "--exp", exp, "--seed", 2023, "--epochs", epochs,
               "--microbatch", 32, "--logical-batch", 32, "--eval-microbatch", 16, "--device", "cuda", "--fast-dn",
               "--batched-boundary", "--cache", "--calibration", "--checkpoint-every", 128, "--stop-file", X / "STOP_REQUESTED",
               "--out", out, "--audio-dir", WX / win / "audio_1hz", "--text-dir", TEXT, "--source", "own_wave_m2d2025_f32_v1",
               "--parent", PARENT, "--allow-partial", "--train-qids", FV / "cohort/train.txt", "--val-qids", FV / "cohort/val.txt",
               "--receipts", WR / win, "--triton"]
    if (out / "last.pth").exists():
        cmd.append("--resume")
    return name, cmd, FVDIR


def detectors():
    for group in DET_BATCHES:
        batch("det_" + "_".join(group), [detector_job(n) for n in group if not trained(n)])
        check_stop()
        for n in group:
            assert trained(n), n
    batch("cache_new", [("Cache_" + n, [DL, "-B", "-X", "utf8", FVDIR / "xfit_cache.py", n, X / n, X / "cache"], FVDIR)
                        for n in NEWDET if not (X / "cache" / f"{n}_seal.json").exists()])
    for n in NEWDET:
        assert (X / "cache" / f"{n}_seal.json").exists(), n


def rr_job(run, prefix, seed):
    return run, [ML, "-B", "-X", "utf8", "train_xm.py", "--versions", prefix, "--name", run, "--seed", seed, "--inputs", prefix,
                 "--pointwise", "--epochs", 20], HERE


def rr_batches(tag, jobs):
    jobs = [j for j in jobs if not (RUNS / j[0] / "summary.json").exists()]
    for i in range(0, len(jobs), PAR):
        batch(f"{tag}_{i // PAR}", jobs[i:i + PAR])
        check_stop()
    for j in jobs:
        assert (RUNS / j[0] / "summary.json").exists(), j[0]


def parallel_check():
    if (AN / "win_parallel.done").exists():
        return
    seeds = ALL[:PAR]
    rr_batches("verifypar", [rr_job(f"VERIFYPAR_RRM_s{s}", "pool3Msemkrmxm", s) for s in seeds])
    sha = lambda r: hashlib.sha256((RUNS / r / "val_scores.json").read_bytes()).hexdigest()
    same = {s: sha(f"VERIFYPAR_RRM_s{s}") == sha(f"RRM_s{s}") for s in seeds}
    event("win_parallel_check", same={str(k): v for k, v in same.items()})
    assert all(same.values()), f"parallel re-runs differ from the serial ones: {same}"
    AN.mkdir(parents=True, exist_ok=True)
    (AN / "win_parallel.done").write_text(json.dumps(same) + "\n", encoding="utf8")


def prep():
    features()
    parallel_check()
    detectors()
    need("poolX", "win_pool.py", "build")
    need("poolXsem", "xin.py", "sem", "--base", "poolX")
    need("poolXsemkxm", "gmemb.py", "--base", "poolXsem", "--fam", "K2023f", "--parts", "f4", "--out", "poolXsemkxm")
    need("poolXsemrmxm", "gmemb.py", "--base", "poolXsem", "--fam", "RM2023f", "--parts", "f4", "--stride", 2, "--out", "poolXsemrmxm")
    need(BASE, "mmerge.py", BASE, "poolXsemkxm", "poolXsemrmxm")
    if not (AN / "win_check.done").exists():
        cpu("win_pool.py", "check")
        AN.mkdir(parents=True, exist_ok=True)
        (AN / "win_check.done").write_text("poolXsemkrmxm filtered to {0,1,2,3} == pool3Msemkrmxm\n", encoding="utf8")


def arm_jobs(letters):
    """(run-name prefix, pending jobs) of the arm with detectors `letters` on top of KAIST orange + green."""
    tag = name_of(letters)
    if tag in EXISTING:
        return EXISTING[tag], []
    name, prefix = f"WIN_{tag}", f"{BASE}_{tag}"
    need(prefix, "win_pool.py", "arm", tag)
    return name, [rr_job(f"{name}_s{s}", prefix, s) for s in ALL]


def run(letters):
    name, jobs = arm_jobs(letters)
    rr_batches(name, jobs)
    return name


def run_all(tag, sets):
    names, jobs = {}, []
    for letters in sets:
        names[letters], j = arm_jobs(letters)
        jobs += j
    rr_batches(tag, jobs)
    return names


def mean_first(name):
    return float(np.mean([json.loads((RUNS / f"{name}_s{s}" / "summary.json").read_text())["val"]["first"] for s in ALL]))


def compare(a, b):
    """a - b on the 341 validation queries, 12 seeds."""
    p = paired(per(a, ALL), per(b, ALL), ALL, 8)
    p["up"] = sum(x > 0 for x in p["per_seed"]); p["down"] = sum(x < 0 for x in p["per_seed"])
    p["better"] = p["diff"] >= 3 and p["up"] >= 8
    p["worse"] = p["diff"] <= -3 and p["down"] >= 8
    return p


def select(log):
    S = ""
    while True:
        base = run(S)
        step = dict(kind="add", current=name_of(S), current_first=mean_first(base), trials={})
        arms = run_all(f"add_{name_of(S)}", [S + c for c in CANDS if c not in S])
        for c in CANDS:
            if c in S:
                continue
            arm = arms[S + c]
            step["trials"][c] = dict(arm=arm, first=mean_first(arm)) | compare(arm, base)
        ok = {c: t for c, t in step["trials"].items() if t["better"]}
        step["chosen"] = max(ok, key=lambda c: ok[c]["diff"]) if ok else None
        log.append(step); event("win_step", **{k: v for k, v in step.items() if k != "trials"})
        if not ok:
            break
        S += step["chosen"]
    while S:
        base = run(S)
        step = dict(kind="remove", current=name_of(S), current_first=mean_first(base), trials={})
        arms = run_all(f"remove_{name_of(S)}", [S.replace(c, "") for c in S])
        for c in S:
            arm = arms[S.replace(c, "")]
            step["trials"][c] = dict(arm=arm, first=mean_first(arm)) | compare(arm, base)
        ok = {c: t for c, t in step["trials"].items() if not t["worse"]}
        step["chosen"] = max(ok, key=lambda c: ok[c]["diff"]) if ok else None
        log.append(step); event("win_step", **{k: v for k, v in step.items() if k != "trials"})
        if not ok:
            break
        S = S.replace(step["chosen"], "")
    return name_of(S)


def main():
    check_stop()
    prep()
    if "--prep" in sys.argv:
        event("win_prep_done"); return
    log = []
    chosen = select(log)
    rrm = run("RW")
    final = dict(selected=chosen, selected_first=mean_first(run(chosen)), rrm_first=mean_first(rrm))
    if chosen == "RW":
        final["decision"] = "keep RRM (the selection returned R + W)"
    else:
        c = compare(run(chosen), rrm)
        final["vs_rrm"] = c
        fewer = len(chosen.replace("none", "")) < 2
        if c["better"]:
            final["decision"] = "switch: the selected set beats RRM by the rule"
        elif not c["worse"] and fewer:
            final["decision"] = "switch: not distinguishable from RRM by the rule, with fewer detectors"
        else:
            final["decision"] = "keep RRM"
    names = sorted({p.name.rsplit("_s", 1)[0] for p in RUNS.glob("WIN_*_s*")} | set(EXISTING.values()))
    out = dict(steps=log, final=final, seeds=list(ALL), arms={a: mean_first(a) for a in names})
    AN.mkdir(parents=True, exist_ok=True)
    (AN / "win.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    event("win_done", **final)


if __name__ == "__main__":
    main()
