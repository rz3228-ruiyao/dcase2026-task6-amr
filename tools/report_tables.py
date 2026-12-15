"""Recreate the final report tables from anonymized run outcomes. Requires NumPy only."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / "docs/results/single_detector"


def unpack(x):
    values = np.frombuffer(x.encode("ascii"), dtype=np.uint8) - 48
    assert np.isin(values, [0, 1]).all()
    return values.astype(float)


def bootstrap(y, group):
    # Each recording contributes all of its queries on every draw.
    _, index = np.unique(group, return_inverse=True)
    n = np.bincount(index)
    totals = np.bincount(index, weights=y)
    draw = np.random.default_rng(62026).integers(len(n), size=(5000, len(n)))
    low, high = np.percentile(100 * totals[draw].sum(1) / n[draw].sum(1), [2.5, 97.5])
    return dict(gain_pp=100*y.mean(), low95_pp=low, high95_pp=high)


def table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    return out.getvalue()


def build(evidence):
    runs, summaries, effects, detections, diagnostics = [], [], [], [], []
    for split in ("validation", "development_test"):
        data = evidence[split]
        systems = data["systems"]
        ids = np.array(data["recording"])
        n = len(ids)
        val = split == "validation"
        assert (n, len(set(ids))) == ((341, 172) if val else (1347, 566))
        assert len(systems["KAIST"]) == 1
        first = {}
        for name, records in systems.items():
            a = np.stack([unpack(r["first"]) for r in records])
            ten = np.stack([unpack(r["top10"]) for r in records])
            first[name] = a
            assert a.shape == ten.shape == (len(records), n) and np.all(a <= ten)
            if val:
                cover = np.stack([unpack(r["covered"]) for r in records])
                assert np.all(ten <= cover)
            for i, r in enumerate(records):
                runs.append(dict(split=split, system=name, detector_seed=r["detector_seed"],
                                 downstream_seed=r["downstream_seed"], queries=n,
                                 hits=int(a[i].sum()), hits_top10=int(ten[i].sum()),
                                 R1=100*a[i].mean(), R10=100*ten[i].mean(), mAP=r["mAP"],
                                 coverage=100*cover[i].mean() if val else None,
                                 R1_if_covered=100*a[i].sum()/cover[i].sum() if val else None))
                if "weights_sha256" in r:
                    detections.append(dict(system=name, seed=r["detector_seed"], hop_s=r["hop_s"],
                                           gate=r["gate"], selected_epoch=r["epoch"],
                                           decoder_hits=r.get("decoder_hits_at_selection"),
                                           total_candidate_intervals=r["candidate_intervals"], combined_hits=int(a[i].sum()),
                                           weights_sha256=r["weights_sha256"],
                                           epoch_predictions_sha256=r["predictions_sha256"],
                                           native_sha256=r.get("native_sha256")))
            summaries.append(dict(split=split, system=name, runs=len(records), queries=n,
                                  R1=100*a.mean(), gain_vs_KAIST_pp=100*(a.mean()-first["KAIST"].mean()),
                                  R10=100*ten.mean(), mAP=np.mean([r["mAP"] for r in records]),
                                  coverage=100*cover.mean() if val else None,
                                  R1_if_covered=100*a.sum()/cover.sum() if val else None))

        def contrast(left, right, mask=None, group="all"):
            if mask is None:
                mask = np.ones(n, dtype=bool)
            y = (first[left].mean(0) - first[right].mean(0))[mask]
            effects.append(dict(split=split, subset=group, system=left, reference=right,
                                queries=int(mask.sum()), **bootstrap(y, ids[mask])))

        for name in systems:
            if name != "KAIST":
                contrast(name, "KAIST")
        if not val:
            winner = evidence["selection"]
            assert set(systems) == {"KAIST", winner}
            common = unpack(data["common"]).astype(bool)
            assert common.sum() == 1333 and np.all(first[winner][:, ~common] == first["KAIST"][:, ~common])
            contrast(winner, "KAIST", common, "audio available")
            continue

        # The locked order only uses R1, number of changes, and candidate source.
        choices = evidence["combinations"]
        assert len(choices) == 8
        best = min(choices, key=lambda k: (-first[k].mean(), 0 if k == "KAIST" else 1+k.count("+"),
                                           k.startswith("Gate")))
        assert best == evidence["selection"]
        assert [len(systems[k]) for k in choices] == [1, 3, 12, 12, 36, 36, 12, 36]
        paired = [(r["detector_seed"], r["downstream_seed"]) for r in systems["Gate+Rerank"]]
        assert paired == [(g["detector_seed"], r["downstream_seed"])
                          for g in systems["Gate"] for r in systems["Rerank"]]
        for k in ("Gate+Refine", "Gate+Refine+Rerank"):
            assert paired == [(r["detector_seed"], r["downstream_seed"]) for r in systems[k]]
        for k, v in systems.items():
            if len(v) == 12:
                assert [r["downstream_seed"] for r in v] == [r["downstream_seed"] for r in systems["Rerank"]]
        for left, right in [
            ("1s gated", "1s plain"), ("Gate", "0.5s plain"), ("0.5s plain", "1s plain"),
            ("Gate", "1s gated"), ("Refine", "Refine narrow"), ("Refine", "Refine wide"),
            ("Rerank", "Rerank 1s"), ("Rerank", "Rerank 4s"), ("Rerank interior", "Rerank"),
            ("Rerank six features zeroed", "Rerank"),
            ("Refine 1Hz", "Refine"), ("Gate+Rerank", "Rerank"), ("Refine+Rerank", "Rerank"),
            ("Gate+Refine+Rerank", "Refine+Rerank"), ("Gate+Refine+Rerank", "Gate+Rerank")
        ]:
            contrast(left, right)

        def matrix(name, field):
            return np.stack([unpack(r[field]) for r in systems[name]])

        def changes(label, subgroup, before, after, mask, near=None):
            delta = (after - before) * mask
            diagnostics.append(dict(comparison=label, subset=subgroup, queries=mask.sum(-1).mean(),
                                    before=(before*mask).sum(-1).mean(), after=(after*mask).sum(-1).mean(),
                                    new_hits=(delta > 0).sum(-1).mean(), lost_hits=(delta < 0).sum(-1).mean(),
                                    net_hits=delta.sum(-1).mean(),
                                    near_misses=((delta > 0)*near).sum(-1).mean() if near is not None else None))

        base, refined, ranked, both = [first[k] for k in ("KAIST", "Refine", "Rerank", "Refine+Rerank")]
        short = unpack(data["short"]).astype(bool)
        assert short.sum() == 66
        all_queries = np.ones(n, bool)
        for label, mask in (("short", short), ("other", ~short), ("all", all_queries)):
            changes("Refine vs KAIST", label, base, refined, mask, unpack(data["baseline_hit_at_05"]))
            if label != "all":
                contrast("Refine", "KAIST", mask, label)
        ten = matrix("KAIST", "top10")
        for label, mask in (("rank 1", base == 1), ("ranks 2-10", ten > base),
                            ("below 10 or absent", ten == 0), ("all", all_queries)):
            changes("Rerank vs KAIST", label, base, ranked, mask)
        # Use the same original first choice in all three comparisons, including
        # queries with no correct candidate among the original misses.
        for name in ("Rerank", "Rerank interior", "Rerank six features zeroed"):
            for label, mask in (("KAIST hit", base == 1), ("KAIST miss", base == 0)):
                changes(name + " vs KAIST", label, base, first[name], mask)
        changes("Add refinement to reranking", "all", ranked, both, all_queries)
        plain = matrix("0.5s plain", "covered")
        gated = matrix("Gate", "covered")
        assert [r["detector_seed"] for r in systems["0.5s plain"]] == [
            r["detector_seed"] for r in systems["Gate"]]
        for label, mask in (("both", plain*gated == 1), ("plain only", plain > gated),
                            ("gated only", gated > plain), ("neither", plain+gated == 0),
                            ("all", np.ones_like(plain))):
            changes("Gating at 0.5s hop", label, first["0.5s plain"], first["Gate"], mask)
        ka, ga = matrix("KAIST", "covered"), matrix("Gate", "covered")
        for label, mask in (("both cover", ka*ga == 1), ("only KAIST", ka > ga),
                            ("only gated", ga > ka), ("exactly one", ga != ka), ("all", np.ones_like(ga))):
            # Keep the same two lists and query split when comparing the two rankings.
            changes("Switch detector without reranking", label, base, first["Gate"], mask)
            changes("Switch detector before reranking", label, np.tile(ranked, (3, 1)),
                    first["Gate+Rerank"], np.repeat(mask, 12, axis=0))
        changes("Recovery by reranking alone", "new hits from refinement alone",
                base, ranked, refined > base)
    return {name + ".csv": table(rows) for name, rows in [
        ("cohorts", evidence["cohorts"]),
        ("runs", runs), ("summary", summaries), ("contrasts", effects),
        ("detector_checkpoints", detections), ("discussion", diagnostics)]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to retain the consistency checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=FOLDER / "evidence.json")
    parser.add_argument("--out", type=Path, default=FOLDER)
    parser.add_argument("--check", action="store_true", help="Compare without writing any files")
    args = parser.parse_args()
    files = build(json.loads(args.input.read_bytes()))
    for name, contents in files.items():
        target = args.out / name
        if args.check:
            if target.read_text(encoding="utf-8") != contents:
                raise SystemExit(f"Mismatch in {name}")
        else:
            args.out.mkdir(exist_ok=True, parents=True)
            target.write_text(contents, encoding="utf-8", newline="\n")
    print("Verified" if args.check else "Wrote", ", ".join(files))
