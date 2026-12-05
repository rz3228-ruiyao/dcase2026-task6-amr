"""D2b: boundary probe on exact boundaries. Is the 160 ms disadvantage a property of the features or of integer labels?

No training. Same M2D-CLAP checkpoint and the same score as D2: cosine between a CLAP-space audio vector and the
query's CLAP text embedding (row 0 of the text features), z-scored per query over the recording; near-boundary AUC =
inside vs outside among points within +/-R s of a true boundary (R = 2 and 1).
Four audio vectors, all computed here from the waveform:
  1s_hop1     1 s windows on the integer grid, centre k+.5          (= the stored 1 Hz features; sanity-checked)
  col160      7 columns of 160 ms per 1 s window, frequency-mean token projected alone (= D2 win_mean, B4, Route 1)
  1s_hop160   1 s windows sliding every 0.16 s, centre c            (new: 1 s context, finer sampling)
  05s_hop160  0.5 s windows sliding every 0.16 s                    (new)
Data:
  clotho   Clotho-Moment validation (synthetic mixtures: the true boundary is start_time / start_time + duration from the
           mixture json, not integer-aligned). Fixed random sample of 1,000 queries (seed 62026), raw audio read from
           raw/clotho-moment/valid/*.tar. Reported overall and by event duration (<= 5 s, 5-15 s, > 15 s).
  castella CASTELLA validation, the D2 query set (all GT windows <= 3 s, 66 queries), integer labels.
Output: RUN/d2b_probe/{clotho,castella}_summary.json and _per_query.jsonl.
Usage: d2b_probe.py [--cpu] [--limit N]   (--limit N: N queries per dataset, smoke test, output to %TEMP%)
"""
import io
import json
import os
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

import d2_probe as d2
from d2_probe import CHECKPOINT, SR, COL, PortableM2D, auc, cosine, librosa
from common import RUN, FEAT, RAW, LABELS, cohort, save

ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
CLOTHO_RAW = ROOT / "raw/clotho-moment/valid"
CLOTHO_TEXT = ROOT / "assets/clotho-moment/m2d2025_f32_v1/text"
CLOTHO_1HZ = ROOT / "assets/nthu_staging/clotho/M2D_audio"
CLOTHO_VAL = Path(__file__).resolve().parents[1] / "upstream/kaist/data/clotho_moment_val_release.jsonl"
DEVICE = d2.DEVICE
LIMIT = d2.LIMIT
OUT = Path(os.environ["TEMP"]) / "d2b_probe_smoke" if LIMIT else RUN / "d2b_probe"
HOP = 0.16


def window_vectors(model, y, duration, width, centres):
    """CLAP-space vector of each window [c - width/2, c + width/2] (zero-padded at the ends)."""
    n, half = int(round(width * SR)), width / 2
    pad = np.pad(y, (n, n))
    waves = [pad[n + int(round((c - half) * SR)):][:n] for c in centres]
    out = []
    for j in range(0, len(waves), 64):
        tok = d2.tokens(model, waves[j:j + 64])                 # [B, 5, T, 768]
        out.append(d2.project(model, tok.reshape(tok.shape[0], -1, 768)).cpu().numpy())
    return np.concatenate(out)


def features(model, y, duration):
    t = int(np.ceil(duration - 1e-6))
    sets = {"1s_hop1": (np.arange(t) + .5, window_vectors(model, y, duration, 1.0, np.arange(t) + .5))}
    times, cols = d2.fine_columns(model, y, "win", duration)
    sets["col160"] = (times, cols["mean"])
    c1 = np.arange(.5, duration - .5 + 1e-9, HOP)
    sets["1s_hop160"] = (c1, window_vectors(model, y, duration, 1.0, c1))
    c5 = np.arange(.25, duration - .25 + 1e-9, HOP)
    sets["05s_hop160"] = (c5, window_vectors(model, y, duration, .5, c5))
    return sets


def stats(times, score, windows, radius):
    inside = np.zeros(len(times), bool)
    near = np.zeros(len(times), bool)
    for a, b in windows:
        inside |= (times >= a) & (times < b)
        for edge in (a, b):
            near |= np.abs(times - edge) <= radius
    z = (score - score.mean()) / (score.std() + 1e-8)
    return auc(z[near & inside], z[near & ~inside])


def clotho_queries():
    rows = [json.loads(l) for l in CLOTHO_VAL.read_text(encoding="utf8").splitlines() if l.strip()]
    random.Random(62026).shuffle(rows)
    rows = rows[:LIMIT or 1000]
    want = {r["qid"]: r for r in rows}
    found = {}
    for tar in sorted(CLOTHO_RAW.glob("*.tar")):
        with tarfile.open(tar) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".json"):
                    meta = json.load(tf.extractfile(m))
                    for fg in meta["fg"]:
                        q = f"{int(fg['qid']):05d}"
                        if q in want:
                            found[q] = (tar, m.name[:-5] + ".wav", fg)
        if len(found) == len(want):
            break
    assert set(found) == set(want), f"missing raw audio for {len(set(want) - set(found))} sampled Clotho queries"
    out = []
    for q, r in want.items():
        tar, wav, fg = found[q]
        exact = [[float(fg["start_time"]), min(float(r["duration"]), float(fg["start_time"]) + float(fg["duration"]))]]
        assert all(abs(x - y) <= .051 for x, y in zip(exact[0], r["relevant_windows"][0])), (q, exact, r)
        out.append(dict(qid=q, vid=r["vid"], duration=float(r["duration"]), windows=exact, tar=tar, wav=wav,
                        event=float(fg["duration"])))
    return out


def run(name, queries, load_wave, text_of, stored_1hz):
    model = PortableM2D(str(CHECKPOINT), flat_features=True).to(DEVICE).eval()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    cache, sanity, per = {}, [], []
    for q in queries:
        key = q["vid"]
        if key not in cache:
            y = load_wave(q)
            cache = {key: features(model, y, q["duration"])}
            ref = stored_1hz(q)
            if ref is not None:
                k = min(len(ref), len(cache[key]["1s_hop1"][1]))
                a, b = cache[key]["1s_hop1"][1][:k], ref[:k]
                sanity.append(float(np.min(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))))
        text = text_of(q)
        row = dict(qid=q["qid"], vid=q["vid"], windows=q["windows"], event=q.get("event"))
        for m, (times, vec) in cache[key].items():
            s = cosine(vec, text)
            row[m] = {f"auc_near{r}": stats(times, s, q["windows"], r) for r in (2, 1)}
        per.append(row)
    methods = ["1s_hop1", "col160", "1s_hop160", "05s_hop160"]

    def summarise(rows):
        res = {}
        for m in methods:
            res[m] = {}
            for r in (2, 1):
                key = f"auc_near{r}"
                xs = [x[m][key] for x in rows if x[m][key] is not None]
                d = [x[m][key] - x["1s_hop1"][key] for x in rows if x[m][key] is not None and x["1s_hop1"][key] is not None]
                res[m][key] = dict(mean=float(np.mean(xs)) if xs else None, n=len(xs))
                if m != "1s_hop1" and d:
                    res[m][key].update(vs_1s_hop1=dict(mean_delta=float(np.mean(d)), better=int(sum(v > 0 for v in d)),
                                                       worse=int(sum(v < 0 for v in d))))
        return res
    summary = dict(dataset=name, queries=len(per), recordings=len({x["vid"] for x in per}), hop=HOP,
                   sanity_1s_hop1_vs_stored_min_cos=min(sanity) if sanity else None, all=summarise(per))
    if name == "clotho":
        for label, lo, hi in (("event_le5s", 0, 5), ("event_5_15s", 5, 15), ("event_gt15s", 15, 1e9)):
            rows = [x for x in per if lo < x["event"] <= hi]
            summary[label] = dict(n=len(rows), **summarise(rows)) if rows else None
    save(OUT / f"{name}_summary.json", summary)
    with (OUT / f"{name}_per_query.jsonl").open("w", encoding="utf8") as f:
        for x in per:
            f.write(json.dumps(x) + "\n")
    print(name, json.dumps({m: {k: v["mean"] for k, v in s.items()} for m, s in summary["all"].items()}), flush=True)
    print(name, "sanity", summary["sanity_1s_hop1_vs_stored_min_cos"], flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # CASTELLA: the D2 query set
    truth = {r["qid"]: r for r in d2.lines(LABELS / "castella_val_release.jsonl")}
    short = [q for q in cohort("val") if all(b - a <= 3 for a, b in truth[q]["relevant_windows"])]
    short = sorted(short, key=lambda q: (truth[q]["vid"], q))[:LIMIT] if LIMIT else sorted(short, key=lambda q: (truth[q]["vid"], q))
    cq = [dict(qid=q, vid=truth[q]["vid"], duration=float(truth[q]["duration"]), windows=truth[q]["relevant_windows"])
          for q in short]
    run("castella", cq,
        lambda q: librosa.load(str(RAW / "val" / (q["vid"] + ".wav")), sr=SR, mono=True)[0],
        lambda q: np.load(FEAT / "text" / ("qid" + q["qid"] + ".npz"))["last_hidden_state"][0],
        lambda q: np.load(FEAT / "audio_1hz" / (q["vid"] + ".npz"))["features"][:int(q["duration"])])
    # Clotho-Moment validation, exact boundaries
    def wave(q):
        with tarfile.open(q["tar"]) as tf:
            data = tf.extractfile(q["wav"]).read()
        return librosa.load(io.BytesIO(data), sr=SR, mono=True)[0]
    run("clotho", sorted(clotho_queries(), key=lambda q: (q["vid"], q["qid"])), wave,
        lambda q: np.load(CLOTHO_TEXT / f"qid{q['qid']}.npz")["last_hidden_state"][0],
        lambda q: np.load(CLOTHO_1HZ / f"{q['vid']}.npz")["features"])


if __name__ == "__main__":
    main()
