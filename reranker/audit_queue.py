"""Final-system checks, two batches (pre-registered 12/10, shared notes "最终系统补充实验（两批）"; user: "两批都做").
Validation only; nothing here trains final models or reads the test set. Resumable; pause: create xfit/STOP_REQUESTED.

Batch 1 -> analysis/audit1.json
  final_ablate.py builds now_<variant> inputs; re-ranker arms NOW_<tag>_s{12 seeds} (4 at a time via par_run.py):
  notext / noset / nop (flags), list (no --pointwise), nosem / inside / noxf / noO / noG / kmem / rmem / nosrc (inputs),
  notextsem (now_nosem + --no-text), top3 / top5 (item 5); CURVE_RRMnoW_s* = curve_xm.py on the final input (item 7).
  Reference RRM_noW; removing R = existing RRM_noRW.
Batch 2 -> analysis/audit2.json
  waits until D: has SPACE_GB free; detectors RM2023s42, HM2023s42, RM2023s17, HM2023s17 one at a time (the exact RM2023 / HM2023
  commands with another --seed), their caches; seed_pool.py build -> xin.py sem -> gmemb.py x2 -> mmerge.py -> seed_pool.py
  check; arms SEED_<T>_s* for T in Rs42 Rs17 Hs42 Hs17 Rxf; decisions for items 4, 5, 6 by the pre-registered rules.
"""
import json
import random
import shutil
import sys
import time

import numpy as np

from dmrep import paired, per
from ex_queue import AN, INP, RUNS, need
from kfit_queue import PARENT, cpu
from win_queue import ALL, PAR, TEXT, WR, WX, batch, compare, mean_first
from xfit_queue import D, DL, FEAT, FV, FVDIR, HERE, ML, X, check_stop, event

D3 = "pool3Msemkrmxm_d3"
REF = "RRM_noW"
SPACE_GB = 22
FLAGS = {"notext": (D3, ["--no-text"]), "noset": (D3, ["--no-set"]), "nop": (D3, ["--no-p"]), "list": (D3, ["LIST"]),
         **{v: (f"now_{v}", []) for v in ("nosem", "inside", "noxf", "noO", "noG", "kmem", "rmem", "nosrc", "top3", "top5")},
         "notextsem": ("now_nosem", ["--no-text"])}
BATCH1 = [t for t in FLAGS if t not in ("top3", "top5")]
DETS = {"RM2023s42": ("G2R", FEAT / "audio_1hz", D / "manifests/m2d2025_f32_v1/castella", 42),
        "HM2023s42": ("G2R", WX / "H" / "audio_1hz", WR / "H", 42),
        "RM2023s17": ("G2R", FEAT / "audio_1hz", D / "manifests/m2d2025_f32_v1/castella", 17),
        "HM2023s17": ("G2R", WX / "H" / "audio_1hz", WR / "H", 17)}
DET_BATCHES = (("RM2023s42",), ("HM2023s42",), ("RM2023s17",), ("HM2023s17",))   # one at a time: two at once exceeded 32 GB RAM (12/10)
SEEDARMS = ("Rs42", "Rs17", "Hs42", "Hs17", "Rxf")


def summary(run):
    return json.loads((RUNS / run / "summary.json").read_text(encoding="utf8"))


def job(run, prefix, seed, flags=(), script="train_xm.py"):
    flags = list(flags)
    point = [] if "LIST" in flags else ["--pointwise"]
    flags = [f for f in flags if f != "LIST"]
    return run, [ML, "-B", "-X", "utf8", script, "--versions", prefix, "--name", run, "--seed", seed, "--inputs", prefix,
                 *point, "--epochs", 20, *flags], HERE


def run_jobs(tag, jobs):
    jobs = [j for j in jobs if not (RUNS / j[0] / "summary.json").exists()]
    for i in range(0, len(jobs), PAR):
        batch(f"{tag}_{i // PAR}", jobs[i:i + PAR])
        check_stop()
    for j in jobs:
        assert (RUNS / j[0] / "summary.json").exists(), j[0]


def arm_row(name):
    s = [summary(f"{name}_s{x}") for x in ALL]
    c = compare(name, REF)
    verdict = "removing it helps (side effect)" if c["better"] else "removing it hurts" if c["worse"] else "not measurable"
    return dict(arm=name, first=round(mean_first(name), 2), top10_pre_dedup=round(float(np.mean([x["val"]["top10"] for x in s])), 2),
                mAP_pre_dedup=round(float(np.mean([x["val"]["mAP"] for x in s])), 2), pool_cover=s[0]["val"]["pool_cover"],
                epochs=[x["best_epoch"] for x in s], verdict=verdict, **c)


def honest(name):
    """Item 7: choose the earliest best epoch on one half of the validation recordings, count on the other half."""
    out = {}
    for s in ALL:
        e = json.loads((RUNS / f"{name}_s{s}" / "epoch_first.json").read_text(encoding="utf8"))
        vids = sorted(set(e["vids"])); random.Random(62026).shuffle(vids)
        half = set(vids[:len(vids) // 2])
        F = np.array(e["first"])                                  # epochs x queries
        a = np.array([v in half for v in e["vids"]])
        pick = lambda m: int(np.argmax(F[:, m].sum(1)))          # earliest best (argmax takes the first maximum)
        cross = int(F[pick(a), ~a].sum() + F[pick(~a), a].sum())
        out[s] = dict(best_epoch_first=int(F.sum(1).max()), best_epoch=int(np.argmax(F.sum(1))) + 1,
                      last_epoch_first=int(F[-1].sum()), split_half_first=cross)
    mean = {k: round(float(np.mean([v[k] for v in out.values()])), 2) for k in ("best_epoch_first", "last_epoch_first", "split_half_first")}
    return dict(per_seed=out, mean=mean, optimism=round(mean["best_epoch_first"] - mean["split_half_first"], 2))


def batch1():
    if (AN / "audit1.json").exists():
        return
    for v in ("nosem", "inside", "noxf", "noO", "noG", "kmem", "rmem", "nosrc", "top3", "top5"):
        need(f"now_{v}", "final_ablate.py", v)
    jobs = [job(f"NOW_{t}_s{s}", FLAGS[t][0], s, FLAGS[t][1]) for t in FLAGS for s in ALL]   # top3 / top5 run here too
    jobs += [job(f"CURVE_RRMnoW_s{s}", D3, s, script="curve_xm.py") for s in ALL]
    run_jobs("audit1", jobs)
    for s in ALL:
        a, b = summary(f"CURVE_RRMnoW_s{s}"), summary(f"{REF}_s{s}")
        assert a["best_epoch"] == b["best_epoch"] and a["val"]["first"] == b["val"]["first"], s
    rows = {t: arm_row(f"NOW_{t}") for t in BATCH1}
    rows["noR"] = arm_row("RRM_noRW")
    out = dict(reference=dict(arm=REF, first=round(mean_first(REF), 2)), arms=rows, seeds=list(ALL),
               curve_reproduces_final=True, item7=honest("CURVE_RRMnoW"),
               side_effects=[t for t, r in rows.items() if r["better"]])
    AN.mkdir(parents=True, exist_ok=True)
    (AN / "audit1.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    event("audit1_done", side_effects=out["side_effects"], optimism=out["item7"]["optimism"])


def trained(name, epochs=200):
    prog = X / name / "progress.json"
    return prog.exists() and json.loads(prog.read_text(encoding="utf8")).get("completed_epochs") == epochs


def detector_job(name, epochs=200):
    exp, audio, receipts, seed = DETS[name]
    out = X / name
    cmd = [DL, "-B", "-X", "utf8", FVDIR / "train_v.py", "--exp", exp, "--seed", seed, "--epochs", epochs,
           "--microbatch", 32, "--logical-batch", 32, "--eval-microbatch", 16, "--device", "cuda", "--fast-dn",
           "--batched-boundary", "--cache", "--calibration", "--checkpoint-every", 128, "--stop-file", X / "STOP_REQUESTED",
           "--out", out, "--audio-dir", audio, "--text-dir", TEXT, "--source", "own_wave_m2d2025_f32_v1",
           "--parent", PARENT, "--allow-partial", "--train-qids", FV / "cohort/train.txt", "--val-qids", FV / "cohort/val.txt",
           "--receipts", receipts, "--triton"]
    if (out / "last.pth").exists():
        cmd.append("--resume")
    return name, cmd, FVDIR


def wait_space():
    told = False
    while shutil.disk_usage(D).free / 2 ** 30 < SPACE_GB:
        if not told:
            event("audit2_waiting_space", free_gb=round(shutil.disk_usage(D).free / 2 ** 30, 1), need_gb=SPACE_GB)
            print("waiting for", SPACE_GB, "GB free on D:", flush=True); told = True
        check_stop(); time.sleep(600)


def pooled(r_arms, h_arms):
    """H - R paired by detector seed: per-query and per-seed hits averaged over the three detector seeds."""
    def avg(arms):
        ps = [per(a, ALL) for a in arms]
        return {s: {q: (ps[0][s][q][0], float(np.mean([p[s][q][1] for p in ps]))) for q in ps[0][s]} for s in ALL}
    p = paired(avg(h_arms), avg(r_arms), ALL, 8)
    p["up"] = sum(x > 0 for x in p["per_seed"]); p["down"] = sum(x < 0 for x in p["per_seed"])
    by_det = [mean_first(h) - mean_first(r) for r, h in zip(r_arms, h_arms)]
    p["by_detector_seed"] = [round(x, 2) for x in by_det]
    p["h_better"] = p["diff"] >= 3 and p["up"] >= 8 and sum(x > 0 for x in by_det) >= 2
    return p


def batch2():
    if (AN / "audit2.json").exists():
        return
    wait_space()
    for group in DET_BATCHES:
        batch("det_" + "_".join(group), [detector_job(n) for n in group if not trained(n)])
        check_stop()
        for n in group:
            assert trained(n), n
    batch("cache_seeds", [("Cache_" + n, [DL, "-B", "-X", "utf8", FVDIR / "xfit_cache.py", n, X / n, X / "cache"], FVDIR)
                          for n in DETS if not (X / "cache" / f"{n}_seal.json").exists()])
    for n in DETS:
        assert (X / "cache" / f"{n}_seal.json").exists(), n
    need("poolY", "seed_pool.py", "build")
    need("poolYsem", "xin.py", "sem", "--base", "poolY")
    need("poolYsemkxm", "gmemb.py", "--base", "poolYsem", "--fam", "K2023f", "--parts", "f4", "--out", "poolYsemkxm")
    need("poolYsemrmxm", "gmemb.py", "--base", "poolYsem", "--fam", "RM2023f", "--parts", "f4", "--stride", 2, "--out", "poolYsemrmxm")
    need("poolYsemkrmxm", "mmerge.py", "poolYsemkrmxm", "poolYsemkxm", "poolYsemrmxm")
    if not (AN / "seed_check.done").exists():
        cpu("seed_pool.py", "check")
        (AN / "seed_check.done").write_text("poolYsemkrmxm {0,1} == pool3Msemkrmxm {0,1}; Rxf val == pool3Msemkrmxm_d3\n",
                                            encoding="utf8")
    for t in SEEDARMS:
        need(f"poolYsemkrmxm_{t}", "seed_pool.py", "arm", t)
    run_jobs("audit2", [job(f"SEED_{t}_s{s}", f"poolYsemkrmxm_{t}", s) for t in SEEDARMS for s in ALL]
             + [job(f"NOW_{t}_s{s}", FLAGS[t][0], s, FLAGS[t][1]) for t in ("top3", "top5") for s in ALL])
    R, H = [REF, "SEED_Rs42", "SEED_Rs17"], ["WIN_H", "SEED_Hs42", "SEED_Hs17"]
    spread = lambda arms: round(max(map(mean_first, arms)) - min(map(mean_first, arms)), 2)
    item4 = dict(R={a: round(mean_first(a), 2) for a in R}, H={a: round(mean_first(a), 2) for a in H},
                 R_spread=spread(R), H_spread=spread(H), H_minus_R=pooled(R, H))
    item4["decision"] = "H better than R: ask the user" if item4["H_minus_R"]["h_better"] else "keep R"
    item5 = {t: arm_row(f"NOW_{t}") for t in ("top3", "top5")}
    better5 = [t for t, r in item5.items() if compare(f"NOW_{t}", REF)["better"]]
    item6 = dict(Rxf=arm_row("SEED_Rxf"))
    item6["Rxf"]["verdict"] = "cross-fitted training candidates better: ask the user" if item6["Rxf"]["better"] else "keep"
    out = dict(seeds=list(ALL), item4=item4, item5=dict(arms=item5, decision=f"fewer candidates better ({better5}): ask the user"
                                                         if better5 else "keep 10"), item6=item6)
    (AN / "audit2.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    event("audit2_done", item4=item4["decision"], item5=out["item5"]["decision"], item6=item6["Rxf"]["verdict"])


def main():
    check_stop()
    event("audit_start")
    batch1()
    if "--batch1" in sys.argv:
        return
    batch2()
    event("audit_done")


if __name__ == "__main__":
    main()
