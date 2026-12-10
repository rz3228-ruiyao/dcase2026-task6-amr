"""New window grids for the detector-window study (pre-registered 12/10, shared notes "检测器窗口的逐步加入实验").

Same frozen M2D-CLAP, same decoding (librosa, 16 kHz mono) and the same trimming as bulk_audio.py's non-anchor grids:
wave = first U samples (U, T, D and the raw-file SHA are read from the existing audio_2s_1hz receipt of the recording, so
exactly the recordings that have the existing wide / odd grids are encoded), window = wave[c - w/2 : c + w/2] with zeros
outside [0, U). Centres in samples: "even" = SR/2 + k*SR (k < T), "odd" = SR + k*SR (k < T - 1).

  H  0.5 s windows, 2 Hz  -> winext/H/audio_1hz (even), winext/H/audio_2hz_odd (odd)      detector exp G2R
  V  2 s windows,   2 Hz  -> winext/V/audio_1hz = hard links to the existing audio_2s_1hz, winext/V/audio_2hz_odd (odd)
  F  4 s windows,   1 Hz  -> winext/F/audio_1hz (even)                                        detector exp G1

Receipts mirror the existing layout (ROOT/manifests/winext/castella/<win>/<grid>/<vid>.json, sha256 of the npz), and the
text receipts are hard-linked, so train_v.py's --receipts check works unchanged.

  win_extract.py check [N]   re-encode the existing audio_2hz_odd (1 s, odd) and audio_2s_1hz (2 s, even) for N recordings
                             with this code and compare with the stored arrays (must pass before "run")
  win_extract.py run WIN...  encode the new grids (idempotent: a file whose receipt matches is skipped)
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from extract import CHECKPOINT, RECEIPT, ROOT, SR, publish, sha
import librosa
import numpy as np
import torch
from portable_m2d import PortableM2D

OLD = ROOT / "assets/castella/m2d2025_f32_v1"
OLD_REC = ROOT / "manifests/m2d2025_f32_v1/castella"
NEW = ROOT / "assets/castella/winext"
NEW_REC = ROOT / "manifests/winext/castella"
RAWS = [ROOT / "raw/castella", ROOT / "raw/castella_recheck_20261123"]
SPEC = {"H": [(SR // 2, "even", "audio_1hz"), (SR // 2, "odd", "audio_2hz_odd")],
        "V": [(2 * SR, "odd", "audio_2hz_odd")],
        "F": [(4 * SR, "even", "audio_1hz")]}
BATCH = 64


def recordings():
    out = []
    for f in sorted((OLD_REC / "audio_2s_1hz").glob("*.json")):
        src = json.loads(f.read_text(encoding="utf8"))["source"]
        wav = [r / s / (src["vid"] + ".wav") for r in RAWS for s in ("train", "val", "test")]
        wav = [w for w in wav if w.is_file()]
        assert wav, src["vid"]
        out.append(dict(vid=src["vid"], wav=wav, U=src["U"], T=src["T"], D=src["D"], N=src["N"], raw=src["raw_sha256"]))
    return out


def decode(rec):
    import hashlib
    for wav in rec["wav"]:          # the file whose SHA-256 equals the receipt's (some were re-acquired on 11/23)
        raw = wav.read_bytes()
        if hashlib.sha256(raw).hexdigest() == rec["raw"]:
            break
    else:
        raise ValueError(f"no raw audio matches the receipt: {rec['vid']}")
    import io
    wave, _ = librosa.load(io.BytesIO(raw), sr=SR, mono=True)
    if len(wave) != rec["N"]:
        raise ValueError(f"decoded length differs: {rec['vid']}")
    return rec, wave[:rec["U"]]


def centres(rec, kind):
    t = rec["T"]
    return (np.arange(t) * SR + SR // 2) if kind == "even" else (np.arange(t - 1) * SR + SR)


class Encoder:
    def __init__(self):
        self.model = PortableM2D(str(CHECKPOINT), flat_features=True).cuda().eval()

    @torch.inference_mode()
    def __call__(self, wave, cs, width):
        padded = np.pad(wave, width // 2)
        windows = np.lib.stride_tricks.sliding_window_view(padded, width)
        out = np.empty((len(cs), 768), np.float32)
        for i in range(0, len(cs), BATCH):
            batch = np.ascontiguousarray(windows[cs[i:i + BATCH]])
            out[i:i + BATCH] = self.model.encode_clap_audio(torch.from_numpy(batch).cuda()).float().cpu().numpy()
        return out


def signature():
    return {"weights": sha(RECEIPT), "code": sha(Path(__file__)), "device": "cuda"}


def write(path, receipt, meta, array):
    publish(path, array, "features")
    publish(receipt, {"source": meta, "recipe": signature(), "shape": list(array.shape), "dtype": "float32",
                      "sha256": sha(path)}, None)


def link_tree(src, dst, pattern):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.glob(pattern):
        target = dst / f.name
        if not target.exists():
            os.link(f, target)
            n += 1
    return n


def check(count):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    recs = recordings()
    pick = recs[:: max(1, len(recs) // count)][:count]
    enc = Encoder()
    worst = {}
    for rec in pick:
        _, wave = decode(rec)
        for width, kind, grid in ((SR, "odd", "audio_2hz_odd"), (2 * SR, "even", "audio_2s_1hz")):
            with np.load(OLD / grid / (rec["vid"] + ".npz")) as f:
                ref = f["features"]
            got = enc(wave, centres(rec, kind), width)
            assert got.shape == ref.shape, (rec["vid"], grid, got.shape, ref.shape)
            worst[grid] = max(worst.get(grid, 0.0), float(np.abs(got - ref).max()))
    print(json.dumps(dict(recordings=len(pick), max_abs_diff=worst)), flush=True)
    assert all(v < 1e-4 for v in worst.values()), worst


def run(wins):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for w in wins:
        print(json.dumps(dict(win=w, text_receipt_links=link_tree(OLD_REC / "text", NEW_REC / w / "text", "*.json"))), flush=True)
    if "V" in wins:
        a = link_tree(OLD / "audio_2s_1hz", NEW / "V/audio_1hz", "*.npz")
        b = link_tree(OLD_REC / "audio_2s_1hz", NEW_REC / "V/audio_1hz", "*.json")
        print(json.dumps(dict(win="V", even_links=[a, b])), flush=True)
    recs = recordings()
    enc = Encoder()
    start, done = perf_counter(), 0
    jobs = [(w, *s) for w in wins for s in SPEC[w]]
    with ThreadPoolExecutor(3) as pool:
        for rec, wave in pool.map(decode, recs):
            for w, width, kind, grid in jobs:
                path = NEW / w / grid / (rec["vid"] + ".npz")
                receipt = NEW_REC / w / grid / (rec["vid"] + ".json")
                cs = centres(rec, kind)
                meta = dict(vid=rec["vid"], raw_sha256=rec["raw"], N=rec["N"], U=rec["U"], T=rec["T"], D=rec["D"],
                            width=width, centers=cs.tolist(), left_pad=np.maximum(0, width // 2 - cs).tolist(),
                            right_pad=np.maximum(0, cs + width // 2 - rec["U"]).tolist())
                if receipt.exists() and path.exists():
                    r = json.loads(receipt.read_text(encoding="utf8"))
                    if r["source"] == meta and r["recipe"] == signature() and r["sha256"] == sha(path):
                        continue
                write(path, receipt, meta, enc(wave, cs, width))
            done += 1
            if done % 50 == 0 or done == len(recs):
                print(json.dumps(dict(recordings=done, of=len(recs), elapsed_s=round(perf_counter() - start, 1))), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        run(sys.argv[2:])
