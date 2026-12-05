"""Full version controller (serial, one GPU). Stages are idempotent; STOP_REQUESTED in this folder pauses.

1. Extract our own M2D grids (audio_1hz, audio_2hz_odd, audio_2s_1hz) for every available train/val/test WAV,
   with the same bulk extractor and receipts as the m2d2025_f32_v1 assets.
2. Freeze the fully covered query cohorts per split.
3. Pick the backbone from the phase-1 NTHU comparison (BiGRU unless BiMamba leads in both seeds).
4. Per seed (2023, then 42): W (2 s / 1 s hop) and R (1 s / 0.5 s hop) detectors on the full training cohort,
   replay caches, quality heads (W+head, R+head, pooled), then seal and score dev-test once.
"""
import subprocess
import sys
import time
from pathlib import Path

from fv_common import (HERE, TASK, ROOT, RUN, FC, OLD, INPUTS, FEAT, RECEIPTS, RAW, LABELS, STOP, PY, SCORE_PY, CLAPENV,
                       GRIDS, PARENTS, read, load, save, lines, event, gpu, cohort)

SEEDS = (2023, 42)
SPLITS = ("train", "val", "test")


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
            if STOP.exists():
                event("paused", job=name)
                return False
            if attempt == 3:
                raise
            time.sleep(3)
    if STOP.exists():
        event("paused", job=name)
        return False
    save(RUN / "done" / f"{name}.json", dict(job=name, result=str(result) if result is not None else None))
    event("completed", job=name)
    return True


def extract(split):
    rows = [r for r in lines(INPUTS / f"{split}.jsonl") if (RAW / split / (r["vid"] + ".wav")).is_file()]
    jsonl = RUN / "extract" / f"{split}.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text("".join(__import__("json").dumps(dict(vid=r["vid"], duration=r["duration"])) + "\n" for r in rows), encoding="utf8")
    ledgers = sorted((OLD / "full_combo_acquisition").glob(f"*/castella-{split}.jsonl"))
    retry = FC / "acquisition_retry" / f"castella-{split}.jsonl"
    if retry.exists():
        ledgers.append(retry)
    gpu("Extract_" + split, CLAPENV, "-B", "-X", "utf8", TASK / "features/bulk_audio.py", "castella", "--jsonl", jsonl,
        "--audio", RAW / split, "--groups", "anchors", "odd", "wide", *(["--acquisition-ledger", *ledgers] if ledgers else []))


def freeze_cohorts():
    coverage = {}
    for split in SPLITS:
        rows = lines(INPUTS / f"{split}.jsonl")
        keep, missing = [], {}
        for r in rows:
            reasons = [g for g in GRIDS if not (FEAT / g / (r["vid"] + ".npz")).is_file() or not (RECEIPTS / g / (r["vid"] + ".json")).is_file()]
            if not (RAW / split / (r["vid"] + ".wav")).is_file():
                reasons.insert(0, "no_wav")
            if not (FEAT / "text" / ("qid" + r["qid"] + ".npz")).is_file():
                reasons.append("text")
            if reasons:
                missing[r["vid"]] = reasons
            else:
                keep.append(r["qid"])
        (RUN / "cohort").mkdir(parents=True, exist_ok=True)
        (RUN / "cohort" / f"{split}.txt").write_text("\n".join(keep) + "\n", encoding="utf8")
        coverage[split] = dict(queries=len(keep), of_queries=len(rows), recordings=len({r["vid"] for r in rows if r["qid"] in set(keep)}),
                               of_recordings=len({r["vid"] for r in rows}), missing_recordings=missing)
    save(RUN / "cohort/coverage.json", coverage)
    return {k: (v["queries"], v["of_queries"], v["recordings"], v["of_recordings"]) for k, v in coverage.items()}


def backbone():
    path = RUN / "backbone.json"
    if path.is_file():
        return read(path)["backbone"]
    # Training must not start before both NTHU pairs are scored: wait for the pair jobs' completion events in
    # full_combination and for the scored validation materials, then decide from the scored replays.
    def scored():
        done = {r.get("job") for r in lines(FC / "events.jsonl") if r.get("state") == "completed"}
        return all(f"NTHU_pair_{s}" in done and (FC / "comparisons" / f"NTHU_{s}" / "val/materials.json").is_file()
                   for s in SEEDS)
    while not scored():
        if STOP.exists():
            raise SystemExit("full_version paused while waiting for phase 1")
        event("waiting_for_phase1_pairs")
        time.sleep(120)
    per_seed = {}
    for seed in SEEDS:
        per_seed[seed] = {m: read(FC / f"{m}_NTHU1s_ft{seed}" / "replay/val/scores.json")["models"]["QG"]["first"]
                          for m in ("BiGRU", "BiMamba")}
        locks = {m: read(FC / f"{m}_NTHU1s_ft{seed}" / "validation_lock.json")["best_hits"] for m in ("BiGRU", "BiMamba")}
        assert locks == per_seed[seed], (seed, locks, per_seed[seed])  # scored replay must equal the locked selection
    choice = "BiMamba" if all(v["BiMamba"] > v["BiGRU"] for v in per_seed.values()) else "BiGRU"
    save(path, dict(backbone=choice, rule="BiGRU unless BiMamba is ahead in both seeds (scored val QG R1@0.7 from the NTHU pairs)",
                    per_seed=per_seed, comparisons=[str(FC / "comparisons" / f"NTHU_{s}") for s in SEEDS]))
    return choice


def train(arm, seed, model):
    exp, audio = {"W": ("G1", "audio_2s_1hz"), "R": ("G2R", "audio_1hz")}[arm[0]]
    out = RUN / arm
    args = ["--exp", exp, "--seed", seed, "--epochs", 200, "--microbatch", 32, "--logical-batch", 32, "--eval-microbatch", 16,
            "--device", "cuda", "--fast-dn", "--batched-boundary", "--cache", "--calibration", "--checkpoint-every", 128,
            "--stop-file", STOP, "--out", out, "--audio-dir", FEAT / audio, "--text-dir", FEAT / "text",
            "--source", "own_wave_m2d2025_f32_v1", "--parent", PARENTS[model], "--allow-partial",
            "--train-qids", RUN / "cohort/train.txt", "--val-qids", RUN / "cohort/val.txt", "--receipts", RECEIPTS]
    args += ["--variant", "R1"] if model == "BiGRU" else ["--triton"]
    if load(out / "progress.json").get("completed_epochs") == 200:
        return out
    if (out / "last.pth").is_file():
        args.append("--resume")
    gpu(arm, PY, "-B", "-X", "utf8", HERE / "train_v.py", *args)
    if STOP.exists():
        return None
    assert load(out / "progress.json")["completed_epochs"] == 200
    return out


def best_epoch(arm):
    import torch
    return torch.load(RUN / arm / "best.pth", map_location="cpu", weights_only=True)["epoch"]


def score(name, split, path):
    subprocess.run([str(SCORE_PY), "-B", "-X", "utf8", str(HERE / "score_v.py"), name, split, str(path)], check=True)


def seed_stages(seed, model):
    W, R = f"W{seed}", f"R{seed}"
    st = []
    for arm in (W, R):
        st.append((arm, lambda arm=arm: train(arm, seed, model)))
        st.append((arm + "_val", lambda arm=arm: score(arm, "val", RUN / arm / f"epoch_{best_epoch(arm):03d}/val_preds.jsonl")))
        st.append(("cache_" + arm, lambda arm=arm: (RUN / "cache" / f"{arm}_seal.json").is_file()
                   or gpu("Cache_" + arm, PY, "-B", "-X", "utf8", HERE / "cache_v.py", arm, RUN / arm)))
    heads = {f"W{seed}_head": (W,), f"R{seed}_head": (R,), f"pooled{seed}": (W, R)}
    for name, sources in heads.items():
        st.append((name, lambda name=name, sources=sources: (RUN / "heads" / name / "test_seal.json").is_file()
                   or gpu("Head_" + name, PY, "-B", "-X", "utf8", HERE / "head_v.py", name, seed, *sources)))
        st.append((name + "_val", lambda name=name: score(name, "val", read(RUN / "heads" / name / "result.json")["predictions"])))
    # Dev-test, once, after every validation selection of this seed is locked.
    tests = {W: RUN / "cache" / f"{W}_test_native.jsonl", R: RUN / "cache" / f"{R}_test_native.jsonl"}
    tests.update({name: RUN / "heads" / name / "test_predictions.jsonl" for name in heads})
    for name, path in tests.items():
        st.append((name + "_test", lambda name=name, path=path: score(name, "test", path)))
    return st


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if STOP.exists():
        raise SystemExit("full_version paused")
    stages = [("Extract_" + s, lambda s=s: extract(s)) for s in SPLITS]
    stages.append(("cohorts", freeze_cohorts))
    for name, op in stages:
        if not step(name, op):
            return
    model = backbone()
    event("backbone", choice=model)
    for seed in SEEDS:
        for name, op in seed_stages(seed, model):
            if not step(name, op):
                return
        event("seed_done", seed=seed)
    # Reference: phase-1 BiGRU NTHU1s on exactly the same frozen cohorts (plus full-population reference).
    # Runs once the NTHU pair replays exist; until then it is deferred (no done marker), and a restart picks it up.
    for seed in SEEDS:
        name = f"BiGRU_NTHU1s_ft{seed}"
        if all((FC / name / "replay" / s / "seal.json").is_file() for s in ("val", "test")):
            if not step("baseline" + str(seed), lambda name=name: subprocess.run(
                    [str(SCORE_PY), "-B", "-X", "utf8", str(HERE / "score_baseline.py"), name], check=True)):
                return
        else:
            event("baseline_deferred", seed=seed, reason="NTHU pair replays not sealed yet")
    event("queue_completed")


if __name__ == "__main__":
    main()
