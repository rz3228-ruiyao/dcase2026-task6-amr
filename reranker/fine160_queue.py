"""160 ms input, re-tested on equal footing (pre-registered 12/10, shared notes "160 ms 输入同等条件重测"). Validation only.
Resumable; pause: create xfit/STOP_REQUESTED. Detectors one at a time (two at once exceed 32 GB RAM).

 0  wait for features/fine_extract.py (fine160 even/odd + winext/C160 for every recording)
 1  plugin self-check: the overlapping-window detector command for 2 epochs, plain (train_v.py) and through train_f160.py with
    the branch off ("strip"): epoch 1-2 metrics and validation predictions must be identical
 2  detectors (the exact RM2023 command, seed 2023, 200 epochs): C160 = arm A (centre 160 ms column of every overlapping 1 s
    window, exp G2R on winext/C160); F160g / F160soft / F160h64 / F160h256 / F160n3 / F160ctx = arm B (Route 1 branch)
 3  caches (xfit_cache.py; cache_f160.py for arm B), detector-level table -> analysis/fine160_detectors.json, best arm B
 4  pools poolF<D> (fine160_pool.py build -> xin sem -> gmemb K2023f / RM2023f -> mmerge -> check -> arm) for C160 and the best
    arm B; re-ranker arms F160_<D>_{add,rep}_s{12 seeds} vs RRM_noW
 5  replication only for a scheme with an arm past the rule: detector seeds 42 and 17, same arms, pooled over the 3 detector
    seeds (audit_queue.pooled; "rep" is paired with the overlapping-window detector's own seed replicates) -> analysis/fine160.json
"""
import json
import statistics

from audit_queue import ALL, AN, REF, arm_row, compare, job, pooled, run_jobs, trained
from common import hit, iou, labels, lines
from ex_queue import INP, need
from kfit_queue import PARENT, cpu
from win_queue import TEXT, WR, WX, batch
from xfit_queue import D, DL, FEAT, FV, FVDIR, X, check_stop, event

FINE = D / "assets/castella/fine160"
RECORDINGS = len(list((D / "manifests/m2d2025_f32_v1/castella/audio_2s_1hz").glob("*.json")))
B_ARMS = {"F160g": dict(kind="gate", hidden=128, groups=7, ctx=0), "F160soft": dict(kind="soft", hidden=128, groups=7, ctx=0),
          "F160h64": dict(kind="gate", hidden=64, groups=7, ctx=0), "F160h256": dict(kind="gate", hidden=256, groups=7, ctx=0),
          "F160n3": dict(kind="gate", hidden=128, groups=3, ctx=0), "F160ctx": dict(kind="gate", hidden=128, groups=7, ctx=1)}
R_SEEDS = {"RM2023": 2023, "RM2023s42": 42, "RM2023s17": 17}
# user, 12/11 11:05: "六七组我觉得先不跑，优先验证到底接上重排器有没有用" -> F160n3 / F160ctx deferred; best arm B is chosen
# among the four trained ones (F160g / F160soft / F160h64 / F160h256) by the same pre-registered key (first, then top10)
DEFERRED = ("F160n3", "F160ctx")
RUN_B = [n for n in B_ARMS if n not in DEFERRED]


def scheme(name):
    """(arm config or None for arm A, seed) of a detector name such as C160, C160s42, F160h64, F160h64s17."""
    for s in (42, 17):
        if name.endswith(f"s{s}"):
            return scheme(name[:-len(f"s{s}")])[0], s
    return (None if name == "C160" else B_ARMS[name]), 2023


def detector_cmd(name, epochs=200, seed=None, cfg="scheme"):
    """The RM2023 command; cfg None = arm A input (train_v.py on winext/C160), "plain" = RM2023 itself, dict = arm B branch."""
    arm, s = scheme(name) if cfg == "scheme" else (cfg, seed)
    out = X / name
    if arm is None:
        head, audio, receipts = [FVDIR / "train_v.py"], WX / "C160" / "audio_1hz", WR / "C160"
    elif arm == "plain":
        head, audio, receipts = [FVDIR / "train_v.py"], FEAT / "audio_1hz", D / "manifests/m2d2025_f32_v1/castella"
    else:
        head = [FVDIR / "train_f160.py", json.dumps(arm, sort_keys=True)]
        audio, receipts = FEAT / "audio_1hz", D / "manifests/m2d2025_f32_v1/castella"
    cmd = [DL, "-B", "-X", "utf8", *head, "--exp", "G2R", "--seed", s, "--epochs", epochs, "--microbatch", 32,
           "--logical-batch", 32, "--eval-microbatch", 16, "--device", "cuda", "--fast-dn", "--batched-boundary", "--cache",
           "--calibration", "--checkpoint-every", 128, "--stop-file", X / "STOP_REQUESTED", "--out", out, "--audio-dir", audio,
           "--text-dir", TEXT, "--source", "own_wave_m2d2025_f32_v1", "--parent", PARENT, "--allow-partial",
           "--train-qids", FV / "cohort/train.txt", "--val-qids", FV / "cohort/val.txt", "--receipts", receipts, "--triton"]
    if (out / "last.pth").exists():
        cmd.append("--resume")
    return name, cmd, FVDIR


def features_ready():
    n = [len(list((FINE / k).glob("*.npz"))) for k in ("even", "odd")]
    m = [len(list((WR / "C160" / g).glob("*.json"))) for g in ("audio_1hz", "audio_2hz_odd")]
    return all(x == RECORDINGS for x in n + m), dict(fine=n, c160_receipts=m, recordings=RECORDINGS)


def self_check():
    done = AN / "fine160_selfcheck.json"
    if done.exists():
        return
    plain = detector_cmd("F160ctl2", 2, 2023, "plain")
    strip = detector_cmd("F160strip2", 2, 2023, dict(kind="strip", hidden=128, groups=7, ctx=0))
    for j in (plain, strip):
        if not (X / j[0] / "epoch_002" / "metrics.json").exists():
            batch(f"f160_{j[0]}", [j])
    rows = {}
    for e in (1, 2):
        a = json.loads((X / "F160ctl2" / f"epoch_{e:03d}" / "metrics.json").read_text(encoding="utf8"))
        b = json.loads((X / "F160strip2" / f"epoch_{e:03d}" / "metrics.json").read_text(encoding="utf8"))
        # bookkeeping fields differ by construction; train_loss differs in the 9th digit between two runs of the plain command
        # itself (epoch 2: the strip run equals RM2023's record exactly, the plain re-run does not), so it gets 1e-6 relative
        keys = [k for k in a if k not in ("utc", "pid", "seconds", "peak_allocated_MiB", "train_loss")]
        same = all(a[k] == b.get(k) for k in keys) and abs(a["train_loss"] - b["train_loss"]) <= 1e-6 * abs(a["train_loss"])
        preds = (X / "F160ctl2" / f"epoch_{e:03d}" / "val_preds.jsonl").read_bytes() == \
                (X / "F160strip2" / f"epoch_{e:03d}" / "val_preds.jsonl").read_bytes()
        rows[e] = dict(metrics_equal=same, val_preds_equal=preds, R1=a.get("R1_at_07"), keys=keys,
                       train_loss=[a["train_loss"], b["train_loss"]],
                       rm2023_val_preds_equal=(X / "RM2023" / f"epoch_{e:03d}" / "val_preds.jsonl").read_bytes() ==
                       (X / "F160strip2" / f"epoch_{e:03d}" / "val_preds.jsonl").read_bytes())
        assert same and preds, (e, {k: (a[k], b.get(k)) for k in keys if a[k] != b.get(k)})
    done.write_text(json.dumps(rows, indent=1), encoding="utf8")
    event("fine160_selfcheck_ok")


def cache(name):
    if (X / "cache" / f"{name}_seal.json").exists():
        return
    script = "xfit_cache.py" if scheme(name)[0] is None else "cache_f160.py"
    batch(f"f160_cache_{name}", [(f"Cache_{name}", [DL, "-B", "-X", "utf8", FVDIR / script, name, X / name, X / "cache"], FVDIR)])
    assert (X / "cache" / f"{name}_seal.json").exists(), name


def detector(name):
    if not trained(name):
        batch(f"f160_det_{name}", [detector_cmd(name)])
        check_stop()
    assert trained(name), name


def val_preds(name):
    """The selected epoch's validation export (identical to cache_v's *_val_native.jsonl: checked on RM2023 / RM2023s42 /
    HM2023s42, 341 of 341 queries). Only the detectors that go on to the re-ranker are cached, to save disk."""
    import torch
    e = torch.load(X / name / "best.pth", map_location="cpu", weights_only=False)["epoch"]
    return {x["qid"]: x["pred_relevant_windows"] for x in lines(X / name / f"epoch_{e:03d}" / "val_preds.jsonl")}


def det_row(name, qids, truth):
    nat = val_preds(name)
    short = [q for q in qids if all(b - a <= 3 for a, b in truth[q])]
    first = sum(hit(nat[q][0], truth[q]) for q in qids)
    errs = []
    for q in qids:
        s, e = nat[q][0][:2]
        best = max(truth[q], key=lambda g: iou((s, e), g))
        if iou((s, e), best) >= .5:
            errs.append((abs(s - best[0]), abs(e - best[1])))
    return dict(first=first, r05=sum(max(iou(nat[q][0][:2], g) for g in truth[q]) >= .5 for q in qids),
                top10=sum(any(hit(w, truth[q]) for w in nat[q][:10]) for q in qids),
                short_n=len(short), short_first=sum(hit(nat[q][0], truth[q]) for q in short),
                short_top10=sum(any(hit(w, truth[q]) for w in nat[q][:10]) for q in short),
                start_err_median=statistics.median(x for x, _ in errs), end_err_median=statistics.median(y for _, y in errs),
                start_err_mean=round(statistics.mean(x for x, _ in errs), 3), end_err_mean=round(statistics.mean(y for _, y in errs), 3),
                n_r05=len(errs))


def detector_table(names):
    import torch
    qids = [it["qid"] for it in torch.load(INP / "pool3Msemkrmxm_d3_val.pt", weights_only=False)]
    truth = {q: [tuple(w) for w in r["relevant_windows"]] for q, r in labels("val").items()}
    rows = {n: det_row(n, qids, truth) for n in [*R_SEEDS, *names]}
    assert rows["RM2023"]["first"] == 137 and rows["RM2023"]["top10"] == 221, rows["RM2023"]   # window study's numbers
    keys = ("first", "r05", "top10", "short_first", "short_top10")
    rng = {k: (min(rows[r][k] for r in R_SEEDS), max(rows[r][k] for r in R_SEEDS)) for k in keys}
    for k in ("start_err_median", "end_err_median", "start_err_mean", "end_err_mean"):
        rng[k] = (min(rows[r][k] for r in R_SEEDS), max(rows[r][k] for r in R_SEEDS))
    for n in names:
        rows[n]["beyond_R_seeds"] = [k for k in keys if rows[n][k] > rng[k][1]] + \
                                    [k for k in ("start_err_median", "end_err_median", "start_err_mean", "end_err_mean")
                                     if rows[n][k] < rng[k][0]]
    return dict(qids=len(qids), rows=rows, R_seed_range=rng)


def pool(d):
    p = f"poolF{d}"
    need(p, "fine160_pool.py", "build", d)
    need(f"{p}sem", "xin.py", "sem", "--base", p)
    need(f"{p}semkxm", "gmemb.py", "--base", f"{p}sem", "--fam", "K2023f", "--parts", "f4", "--out", f"{p}semkxm", "--ref", "pool3Msem")
    need(f"{p}semrmxm", "gmemb.py", "--base", f"{p}sem", "--fam", "RM2023f", "--parts", "f4", "--stride", 2, "--out", f"{p}semrmxm",
         "--ref", "pool3Msem")
    need(f"{p}semkrmxm", "mmerge.py", f"{p}semkrmxm", f"{p}semkxm", f"{p}semrmxm")
    mark = AN / f"fine160_poolcheck_{d}.done"
    if not mark.exists():
        cpu("fine160_pool.py", "check", d)
        mark.write_text("{0,1,2} == pool3Msemkrmxm_d3 on train and val_v0-3\n", encoding="utf8")
    cpu("fine160_pool.py", "arm", d)


def system(d, tags=("add", "rep")):
    pool(d)
    run_jobs(f"f160_{d}", [job(f"F160_{d}_{t}_s{s}", f"poolF{d}semkrmxm_{t}", s) for t in tags for s in ALL])
    return {t: arm_row(f"F160_{d}_{t}") for t in tags}


def main():
    check_stop()
    event("fine160_start")
    ok, info = features_ready()
    assert ok, info
    self_check()
    names = ["C160", *RUN_B]
    for n in names:
        detector(n)
    det = detector_table(names)
    det["deferred"] = list(DEFERRED)
    best_b = max(RUN_B, key=lambda n: (det["rows"][n]["first"], det["rows"][n]["top10"]))
    det["best_B"] = best_b
    (AN / "fine160_detectors.json").write_text(json.dumps(det, indent=1), encoding="utf8")
    event("fine160_detectors_done", best_B=best_b)
    out = dict(reference=REF, detectors=det, system={}, replication={})
    for d in ("C160", best_b):
        cache(d)
        rows = system(d)
        rows["add"]["decision"] = "adds something: replicate" if rows["add"]["better"] else "nothing added"
        rows["rep"]["decision"] = ("better than the overlapping window: replicate" if rows["rep"]["better"] else
                                   "worse than the overlapping window" if rows["rep"]["worse"] else "not distinguishable")
        out["system"][d] = rows
    (AN / "fine160.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    for d in ("C160", best_b):
        tags = [t for t in ("add", "rep") if out["system"][d][t]["better"]]
        if not tags:
            continue
        import shutil
        free = shutil.disk_usage(D).free / 2 ** 30
        if free < 20:
            event("fine160_replication_needs_space", scheme=d, free_gb=round(free, 1), need_gb=20)
            raise SystemExit(f"replication of {d} needs about 20 GB free on D:, have {free:.1f}")
        for s in (42, 17):
            detector(f"{d}s{s}")
            cache(f"{d}s{s}")
        rep = {}
        for t in tags:
            for s in (42, 17):
                system(f"{d}s{s}", (t,))
            h = [f"F160_{d}_{t}", f"F160_{d}s42_{t}", f"F160_{d}s17_{t}"]
            r = [REF] * 3 if t == "add" else [REF, "SEED_Rs42", "SEED_Rs17"]
            p = pooled(r, h)
            rep[t] = dict(arms=h, reference=r, pooled=p, decision="passes: ask the user" if p["h_better"] else "does not replicate")
        out["replication"][d] = rep
        (AN / "fine160.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    event("fine160_done", system={d: {t: r["decision"] for t, r in v.items()} for d, v in out["system"].items()},
          replication={d: {t: r["decision"] for t, r in v.items()} for d, v in out["replication"].items()})


if __name__ == "__main__":
    main()
