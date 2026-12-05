"""D2 step 0: are 160 ms M2D fine tokens sharper at short-event boundaries than the 1 s window vector?

Validation only, no training. For val queries whose GT windows are all <= 3 s:
  * 1s     : stored audio_1hz CLAP vector per second (centre k+0.5)
  * win    : each 1 s window encoded alone; 7 time columns of 160 ms
  * chunk  : 10 s chunks, 50% overlap, middle 5 s kept; columns re-assigned by centre time
Fine columns are mapped to CLAP space by M2D's semantic projection, either the frequency-mean token alone
("mean") or the column's 5 frequency tokens ("f5"). Score = cosine with the query's CLAP text embedding
(BERT [CLS], which M2D-CLAP uses without a text projection; row 0 of the stored text features).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from common import RUN, FEAT, RAW, LABELS, cohort, save
ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
sys.path.insert(0, str(ROOT / "envs/m2d_extra"))
sys.path.insert(0, str(ROOT / "cache/3d0c4de9447c404a8d3f9f37e04f53bc902e09b3"))
os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "cache/numba"))
import librosa
from portable_m2d import PortableM2D

CHECKPOINT = ROOT / "models/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth"
SR, COL = 16000, 0.16
OUT = RUN / "d2_probe"
DEVICE = "cpu" if "--cpu" in sys.argv else "cuda"
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
if LIMIT:
    OUT = Path(os.environ["TEMP"]) / "d2_probe_smoke"


def lines(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf8").splitlines() if x.strip()]


@torch.inference_mode()
def tokens(model, waves):
    """Patch tokens [B, 5, T, 768] (frequency, time) for a batch of equal-length waves."""
    x = torch.from_numpy(np.stack(waves)).to(DEVICE)
    emb = model.encode(x)  # flat (f t) order
    b, n, d = emb.shape
    return emb.reshape(b, 5, n // 5, d)


@torch.inference_mode()
def project(model, tok):
    """tok [N, k, 768] -> CLAP-space [N, 768] through the semantic projection."""
    out = []
    for i in range(0, len(tok), 512):
        out.append(model.backbone.audio_proj(tok[i:i + 512]))
    return torch.cat(out)


def fine_columns(model, y, method, duration):
    """Returns centres [M] and two CLAP-space column sets (mean token, 5 frequency tokens) [M, 768]."""
    t = int(duration)
    centres, mean_tok, f5_tok = [], [], []
    if method == "win":
        waves = [np.pad(y, (0, max(0, (k + 1) * SR - len(y))))[k * SR:(k + 1) * SR] for k in range(t)]
        for j in range(0, len(waves), 64):
            tok = tokens(model, waves[j:j + 64])  # [B,5,7,768]
            for b in range(tok.shape[0]):
                k = j + b
                # 7 columns per 1 s window; the 7th is mostly padding, so its centre is clipped into the second.
                keep = list(range(tok.shape[2]))
                centres += [k + min((c + .5) * COL, .98) for c in keep]
                mean_tok.append(tok[b, :, keep].mean(0))
                f5_tok.append(tok[b, :, keep].permute(1, 0, 2))
    else:
        total = min(len(y) / SR, float(t))
        starts = [float(s) for s in np.arange(0, max(total - 10, 0) + 1e-9, 5.0)]
        if starts[-1] + 10 < total:
            starts.append(total - 10)
        lo = 0.
        for i, s in enumerate(starts):
            a = int(round(s * SR))
            wave = y[a:a + 10 * SR]
            last = i == len(starts) - 1
            hi = total if last else s + 7.5
            if len(wave) < SR:
                continue
            tok = tokens(model, [wave])[0]  # [5,T,768]
            keep = [c for c in range(tok.shape[1]) if lo <= s + (c + .5) * COL < hi]
            lo = hi
            centres += [s + (c + .5) * COL for c in keep]
            mean_tok.append(tok[:, keep].mean(0))
            f5_tok.append(tok[:, keep].permute(1, 0, 2))
    mean_tok = torch.cat(mean_tok)
    f5_tok = torch.cat(f5_tok)
    order = np.argsort(centres, kind="stable")
    centres = np.asarray(centres)[order]
    return centres, {"mean": project(model, mean_tok[:, None])[order].cpu().numpy(),
                     "f5": project(model, f5_tok)[order].cpu().numpy()}


def cosine(a, t):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    return a @ (t / np.linalg.norm(t))


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def boundary_stats(times, score, windows, radius=2.0):
    inside = np.zeros(len(times), bool)
    for a, b in windows:
        inside |= (times >= a) & (times < b)
    near = np.zeros(len(times), bool)
    for a, b in windows:
        for edge in (a, b):
            near |= np.abs(times - edge) <= radius
    z = (score - score.mean()) / (score.std() + 1e-8)
    pos, neg = z[near & inside], z[near & ~inside]
    profile = {}
    for a, b in windows:
        for edge, sign in ((a, 1), (b, -1)):
            for tt, zz in zip(times, z):
                off = sign * (tt - edge)  # >0 means inside the event
                if abs(off) <= radius:
                    key = round(np.floor(off / COL) * COL + COL / 2, 2)
                    profile.setdefault(key, []).append(zz)
    return dict(auc_near=auc(pos, neg), auc_all=auc(z[inside], z[~inside]),
                contrast_near=float(pos.mean() - neg.mean()) if len(pos) and len(neg) else None,
                n_in=int((near & inside).sum()), n_out=int((near & ~inside).sum())), profile


def main():
    ids = cohort("val")
    truth = {r["qid"]: r for r in lines(LABELS / "castella_val_release.jsonl")}
    short = [q for q in ids if all(b - a <= 3 for a, b in truth[q]["relevant_windows"])]
    model = PortableM2D(str(CHECKPOINT), flat_features=True).to(DEVICE).eval()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    vids = sorted({truth[q]["vid"] for q in short})
    if LIMIT:
        vids = vids[:LIMIT]
        short = [q for q in short if truth[q]["vid"] in vids]
    per_query, profiles, sanity = [], {}, []
    cache = {}
    for vid in vids:
        duration = truth[next(q for q in short if truth[q]["vid"] == vid)]["duration"]
        y, _ = librosa.load(str(RAW / "val" / (vid + ".wav")), sr=SR, mono=True)
        anchors = np.load(FEAT / "audio_1hz" / (vid + ".npz"))["features"][:int(duration)]
        entry = {"1s": (np.arange(len(anchors)) + .5, {"vec": anchors})}
        for method in ("win", "chunk"):
            entry[method] = fine_columns(model, y, method, duration)
        # Pipeline check: the semantic projection of a whole 1 s window reproduces the stored 1 s vector.
        with torch.inference_mode():
            k = min(3, len(anchors) - 1)
            tok = tokens(model, [np.pad(y, (0, max(0, (k + 1) * SR - len(y))))[k * SR:(k + 1) * SR]])
            whole = model.backbone.audio_proj(tok.reshape(1, -1, 768)).cpu().numpy()[0]
        sanity.append(float(cosine(whole[None], anchors[k])[0]))
        cache[vid] = entry
    for q in short:
        r = truth[q]
        text = np.load(FEAT / "text" / ("qid" + q + ".npz"))["last_hidden_state"][0]
        row = dict(qid=q, vid=r["vid"], windows=r["relevant_windows"], duration=r["duration"])
        for method, (times, sets) in cache[r["vid"]].items():
            for kind, vec in sets.items():
                name = f"{method}_{kind}"
                stats, prof = boundary_stats(times, cosine(vec, text), r["relevant_windows"])
                row[name] = stats
                for key, vals in prof.items():
                    profiles.setdefault(name, {}).setdefault(key, []).extend(vals)
        per_query.append(row)
    methods = [k for k in per_query[0] if isinstance(per_query[0][k], dict)]
    summary = {}
    for m in methods:
        vals = [r[m] for r in per_query]
        def mean(key):
            xs = [v[key] for v in vals if v[key] is not None]
            return dict(mean=float(np.mean(xs)), n=len(xs)) if xs else None
        summary[m] = dict(auc_near=mean("auc_near"), auc_all=mean("auc_all"), contrast_near=mean("contrast_near"),
                          profile={k: float(np.mean(v)) for k, v in sorted(profiles[m].items())})
    # Paired comparison of near-boundary AUC against the 1 s vector, per query.
    for m in methods:
        if m == "1s_vec":
            continue
        d = [r[m]["auc_near"] - r["1s_vec"]["auc_near"] for r in per_query
             if r[m]["auc_near"] is not None and r["1s_vec"]["auc_near"] is not None]
        summary[m]["vs_1s_auc_near"] = dict(mean_delta=float(np.mean(d)), better=int(sum(x > 0 for x in d)),
                                            worse=int(sum(x < 0 for x in d)), n=len(d))
    out = dict(queries=len(short), recordings=len(vids), rule="all GT windows <= 3 s; val 338",
               sanity_whole_window_vs_stored_cosine=dict(min=min(sanity), mean=float(np.mean(sanity))),
               radius_s=2.0, column_s=COL, summary=summary)
    save(OUT / "summary.json", out)
    with (OUT / "per_query.jsonl").open("w", encoding="utf8") as f:
        for r in per_query:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "summary"}))
    for m, s in summary.items():
        print(m, {k: (v["mean"] if isinstance(v, dict) and "mean" in v else v) for k, v in s.items() if k != "profile"})


if __name__ == "__main__":
    main()
