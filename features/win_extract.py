"""Read the audio used to extract the one-second features, with the same crop."""
import json
import librosa
import numpy as np
from extract import ROOT, SR
OLD = ROOT / "assets/castella/m2d2025_f32_v1"
OLD_REC = ROOT / "manifests/m2d2025_f32_v1/castella"
RAWS = [ROOT / "raw/castella", ROOT / "raw/castella_recheck_20261123"]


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
