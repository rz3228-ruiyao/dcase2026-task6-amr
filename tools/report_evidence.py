"""Build anonymized evidence for the single-detector report from frozen local outputs.

Requires the project workspace and CASTELLA files. For public reproduction from
the checked-in evidence only, use report_tables.py. No model fitting or test scoring.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "upstream/kaist/src"))
from standalone_eval.eval import compute_mr_ap

SYSTEMS = {
    "000": "KAIST", "100": "Gate", "010": "Refine", "001": "Rerank",
    "110": "Gate+Refine", "101": "Gate+Rerank", "011": "Refine+Rerank",
    "111": "Gate+Refine+Rerank",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    by_id = {r["qid"]: r for r in rows}
    assert len(rows) == len(by_id)
    return by_id


def bits(values):
    assert np.isin(values, [0, 1]).all()
    return "".join(map(str, np.asarray(values, int)))


def encode(row, a, detector_seed, seed=None):
    top, ten = a[:, 0], a[:, 2]
    assert top.sum() == row["first"] and np.all(top <= ten)
    assert abs(100 * ten.mean() - row["r10_07"]) < 1e-8
    result = dict(detector_seed=detector_seed, downstream_seed=seed, mAP=row["mAP"],
                  first=bits(top), top10=bits(ten))
    if a.shape[1] == 5:
        assert np.all(ten <= a[:, 4])
        assert abs(100 * a[:, 4].mean() - row["coverage"]) < 1e-8
        result["covered"] = bits(a[:, 4])
    return result


def detector_run(path, ids, truth, seed, epoch, weight, hop, gate, native=None):
    # The native export applies the duration cap. The epoch archive retains full
    # precision probabilities and the saliency segments from the same model.
    decoder = lines(native) if native is not None else None
    predictions = lines(path)
    assert set(ids) <= set(predictions)
    ranked, values, sizes = [], [], []
    for q in ids:
        row, gold = predictions[q], truth[q]
        assert row["vid"] == gold["vid"]
        assert [d[0] for d in row["decoder"]] == list(range(10))
        boxes = [d[1:4] for d in row["decoder"]] + [g[:3] for g in row["green"]]
        assert 10 <= len(boxes) <= 20
        if decoder is None:
            best = [[*boxes[i][:2], score] for i, score in row["ranked"]["G"][:10]]
        else:
            slots = sorted(range(10), key=lambda j: -boxes[j][2])
            for j, box in zip(slots, decoder[q]["pred_relevant_windows"], strict=True):
                assert abs(box[2] - boxes[j][2]) < 0.00021
                boxes[j] = [*box[:2], boxes[j][2]]
            best = sorted(boxes, key=lambda b: -b[2])[:10]
        ranked.append(dict(qid=q, pred_relevant_windows=best))
        sizes.append(len(boxes))

        def hit(box, threshold=0.7):
            a, b = box[:2]
            return any((min(b, e) - max(a, s)) >= threshold * (max(b, e) - min(a, s))
                       for s, e in gold["relevant_windows"])

        values.append([hit(best[0]), hit(best[0], 0.5), any(map(hit, best)),
                       0, any(map(hit, boxes))])
    ap = compute_mr_ap(ranked, [truth[q] for q in ids], num_workers=1)["average"]
    a = np.array(values, dtype=int)
    m = dict(first=int(a[:, 0].sum()), r10_07=100*a[:, 2].mean(),
             coverage=100*a[:, 4].mean(), mAP=ap)
    result = encode(m, a, seed)
    result.update(hop_s=hop, gate=gate, epoch=epoch, candidate_intervals=sum(sizes),
                  weights_sha256=sha(weight), predictions_sha256=sha(path))
    return result


def detectors(data, paired, released, ids, truth):
    pools = {}
    pools["KAIST"] = [detector_run(data / "runs/full_combination/released/val/predictions.jsonl",
                                    ids, truth, 2023, None, released, 1, False)]
    for name, prefix, hop, gate in [
        ("1s plain", "K2023", 1, False), ("1s gated", "F160Kg", 1, True),
        ("0.5s plain", "RM2023", 0.5, False), ("Gate", "F160g", 0.5, True)
    ]:
        pools[name] = []
        for seed in (2023, 42, 17):
            tag = prefix + ("" if seed == 2023 else f"s{seed}")
            x = paired / "xfit"
            if not (x / tag).is_dir():
                x = data / "runs/rerank_v2/xfit"
            folder = x / tag
            seal = read(x / "cache" / f"{tag}_seal.json")
            best = read(folder / "calibration_200.json")
            epoch = seal["epoch"]
            assert seal["rate"] * hop == 1 and best["horizon"] == 200
            assert epoch == best["best_epoch"] and best["best_hits"] == seal["hits"]
            stem = folder / "fusion_selection" / f"epoch_{epoch:03d}"
            stamp = read(stem.with_suffix(".json"))
            native = x / "cache" / f"{tag}_val_native.jsonl"
            assert sha(native) == seal["splits"]["val"]["native_sha256"]
            rec = detector_run(Path(str(stem) + "_predictions.jsonl"), ids, truth, seed,
                               epoch, folder / "best.pth", hop, gate, native)
            rec["native_sha256"] = sha(native)
            assert rec["weights_sha256"] == seal["weight_sha"] == best["model_sha256"]
            assert rec["predictions_sha256"] == stamp["predictions_sha"]
            assert stamp["epoch"] == epoch and stamp["n"] == len(ids)
            rec["decoder_hits_at_selection"] = seal["hits"]
            pools[name].append(rec)
        print(name, [r["first"].count("1") for r in pools[name]], flush=True)
    return pools


def describe_cohorts(study, data, val, test):
    """Count queries and unique annotated durations without copying text or audio."""
    import wave
    output = []
    groups = set()
    for split in ("train", "val", "test"):
        rows = lines(data / "manifests/official_35fcbaf" / f"castella_{split}_release.jsonl")
        if split == "test":
            used = set(test["qids"].tolist())
            assert used == set(rows)
        else:
            path = study / "pools" / f"F160g_{split}.json"
            assert sha(path) == read(study / "export.json")["pools"][path.name]["sha256"]
            used = set(read(path))
            if split == "val":
                assert used == set(val["qids"].tolist())
        spans = {rows[q]["vid"]: rows[q]["duration"] for q in used}
        assert not groups.intersection(spans)
        groups.update(spans)
        missing = length = 0
        for q in set(rows) - used:
            raw = data / "raw/castella" / split / (rows[q]["vid"] + ".wav")
            if not raw.exists():
                missing += 1
                continue
            with wave.open(str(raw)) as f:
                assert f.getnframes()/f.getframerate() - rows[q]["duration"] >= 1
            length += 1
        audio = {q for q, ok in zip(test["qids"], test["common"], strict=True) if ok} if split == "test" else used
        audio_spans = {rows[q]["vid"]: rows[q]["duration"] for q in audio}
        output.append(dict(split=split, audio_queries=len(audio), audio_recordings=len(audio_spans),
                           audio_hours=sum(audio_spans.values())/3600,
                           audio_queries_per_recording=len(audio)/len(audio_spans),
                           audio_multiple_intervals=sum(len(rows[q]["relevant_windows"]) > 1 for q in audio), available_queries=len(rows), used_queries=len(used),
                           used_recordings=len(spans), hours=sum(spans.values())/3600,
                           queries_per_recording=len(used)/len(spans),
                           multiple_intervals=sum(len(rows[q]["relevant_windows"]) > 1 for q in used),
                           excluded_missing=missing, excluded_duration=length,
                           baseline_fallback=int((~test["common"]).sum()) if split == "test" else 0))
    return output


def pack(archive, data, released):
    study = archive / "dualpool_v1"
    ref = archive / "refiner_v1"
    paired = archive / "paired_v2/runs/rerank_v2"
    seal = read(study / "COMPLETE.json")
    for filename, expected in seal["files"].items():
        assert sha(study / filename) == expected, filename
    assert sha(ref / "results.json") == read(ref / "COMPLETE.json")["results"]
    plan = read(study / "plan.json")
    val = read(study / "validation.json")
    test = read(study / "results.json")
    lock = read(study / "selection.json")
    assert lock["winner"] == test["winner"] == seal["winner"] == "011"
    assert lock["validation"] == sha(study / "validation.json")
    assert lock["plan"] == sha(study / "plan.json")
    seeds = plan["seeds"]
    det = dict(zip(plan["detectors"], plan["detector_seeds"], strict=True))
    z = np.load(study / "val_per_query.npz", allow_pickle=False)
    ids = z["qids"].tolist()
    truth_path = data / "manifests/official_35fcbaf/castella_val_release.jsonl"
    truth = lines(truth_path)
    assert len(ids) == 341 and [truth[q]["vid"] for q in ids] == z["vids"].tolist()
    models = detectors(data, paired, released, ids, truth)
    for k, name in SYSTEMS.items():
        runs = []
        for row, a in zip(val["per"][k], z[k].reshape(-1, 341, 5), strict=True):
            runs.append(encode(row, a, det.get(row["detector"], 2023), row["seed"]))
        if name in models:
            for actual, target in zip(models[name], runs, strict=True):
                assert all(actual[key] == v for key, v in target.items()), (name, target["detector_seed"])
        else:
            models[name] = runs

    # Preserve candidate identity across boundary adjustments, before deduplication.
    controls = read(ref / "COMPLETE.json")["code"]["controls"]
    locked = read(ref / "joint/sealed.json")["scores"]
    for seed, item in zip(seeds, models["Refine+Rerank"], strict=True):
        original, revised = f"KA_A_base_s{seed}", f"E3_s{seed}"
        a = paired / "runs" / original / "val_scores.json"
        b = ref / "joint/scores" / (revised + ".json")
        assert sha(a) == controls[original]["scores"] and sha(b) == locked[revised]
        x, y = read(a), read(b)
        assert x["qids"] == ids == y["qids"] and seed == item["downstream_seed"]
        item["same_winner"] = bits([np.argmax(u) == np.argmax(v)
                                    for u, v in zip(x["scores"], y["scores"], strict=True)])

    extra = np.load(ref / "results_per_query.npz", allow_pickle=False)
    assert extra["qids"].tolist() == ids and np.array_equal(extra["D1"], z["010"])
    for name, k in [("Refine narrow", "D2"), ("Refine wide", "D3"), ("Refine 1Hz", "D6")]:
        meta = read(ref / "results.json")["per_run"][k]
        models[name] = [encode(row, a, 2023, row["seed"])
                        for row, a in zip(meta, extra[k][0], strict=True)]
    prior = read(archive / "paired_v2/paired.json")
    assert seeds == prior["reranker_seeds"]
    candidates = lines(data / "runs/full_combination/released/val/predictions.jsonl")
    for tag, name in [("inside", "Rerank interior"), ("w1", "Rerank 1s"), ("w4", "Rerank 4s"),
                      ("zero6", "Rerank six features zeroed")]:
        models[name] = []
        for seed in seeds:
            folder = paired / "runs" / f"KA_A_{tag}_s{seed}"
            logits = read(folder / "val_scores.json")
            assert logits["qids"] == ids and len(logits["scores"]) == len(ids)
            # Training summaries do not deduplicate. Use the reported final order.
            submitted, raw = [], []
            for q, scores in zip(ids, logits["scores"], strict=True):
                cand = candidates[q]
                boxes = [x[1:3] for x in sorted(cand["decoder"])] + [x[:2] for x in cand["green"]]
                assert len(scores) == len(boxes)
                seen, ranked = set(), []
                for j in sorted(range(len(scores)), key=lambda i: -scores[i]):
                    if tuple(boxes[j]) in seen:
                        continue
                    seen.add(tuple(boxes[j]))
                    ranked.append([*boxes[j], scores[j]])
                    if len(ranked) == 10:
                        break
                submitted.append(dict(qid=q, pred_relevant_windows=ranked))
                hits = [any(10 * (min(b, e) - max(a, s)) >= 7 * (max(b, e) - min(a, s))
                            for s, e in truth[q]["relevant_windows"]) for a, b, _ in ranked]
                raw.append((hits[0], any(hits)))
            ap = compute_mr_ap(submitted, [truth[q] for q in ids], num_workers=1)["average"]
            first, ten = np.array(raw).T
            item = dict(detector_seed=2023, downstream_seed=seed, mAP=ap,
                        first=bits(first), top10=bits(ten), covered=models["KAIST"][0]["covered"])
            assert first.sum() == read(folder / "summary.json")["val"]["first"]
            models[name].append(item)
        full = prior["kaist_only"][tag]["rr"]
        assert [a["first"].count("1") for a in models[name]] == full["per"]
        assert abs(np.mean([a["mAP"] for a in models[name]]) - full["ap"]) < 1e-9
        assert abs(np.mean([a["top10"].count("1") for a in models[name]]) - full["t10"]) < 1e-9

    test_data = np.load(study / "per_query.npz", allow_pickle=False)
    dev = {}
    for k, group in read(study / "predictions_ready.json")["groups"].items():
        dev[SYSTEMS[k]] = []
        for run, a in zip(group[0], test_data[k][0], strict=True):
            row = test["per_run"][run]["full"]
            metrics = dict(first=row["first"], r10_07=row["r10_07_pct"], mAP=row["map_pct"])
            seed = int(run.split("_s")[-1]) if k != "000" else None
            dev[SYSTEMS[k]].append(encode(metrics, a, 2023, seed))

    def cohorts(x):
        return np.unique(x["vids"], return_inverse=True)[1].tolist()

    return dict(version=1, selection=SYSTEMS[lock["winner"]], combinations=list(SYSTEMS.values()),
                cohorts=describe_cohorts(study, data, z, test_data),
                hashes={path.name: sha(path) for path in [
                    study / "selection.json", study / "plan.json", study / "validation.json",
                    study / "results.json", archive / "paired_v2/paired.json", truth_path]},
                validation=dict(recording=cohorts(z), short=bits(z["short"]),
                                baseline_hit_at_05=bits(z["000"][0, 0, :, 1]), systems=models),
                development_test=dict(recording=cohorts(test_data), common=bits(test_data["common"]),
                                      systems=dev))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to retain the consistency checks")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--released", type=Path, required=True, help="Released KAIST checkpoint")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    payload = pack(args.archive, args.data, args.released)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, indent=1, allow_nan=False)
        out.write("\n")
    print("Wrote", args.out)
