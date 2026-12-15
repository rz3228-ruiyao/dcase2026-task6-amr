"""Development test only. Crop the extra recordings to their annotated durations."""
import json
from pathlib import Path

import numpy as np
import torch
import fine_extract as fe
import bulk_audio
from extract import Cache, CHECKPOINT, GROUP, SR, ROOT
from portable_m2d import PortableM2D

RAW = ROOT / "raw/castella/test"
STORED = ROOT / "assets/castella/m2d2025_f32_v1"
ORIGINAL_PLAN = bulk_audio.plan


class TreeCache(Cache):
    def __init__(self, name):
        super().__init__("castella", "cuda")
        self.base = ROOT / "assets/castella" / name
        self.receipts = ROOT / "manifests" / name / "castella"


def testtime_plan(clip, group, cache, acquisition_logs):
    """bulk_audio.plan for odd/wide without the tail-audit gate (geometry and cropping unchanged)."""
    n, duration = len(clip.wave), clip.duration
    u = min(n, int(SR * duration))
    t = u // SR
    width = 2 * SR if group == "wide" else SR
    wave = clip.wave[:u]
    limit = t - 1 if group == "odd" else t
    centers = (np.arange(limit) * SR + (SR if group == "odd" else SR // 2)).astype(np.int64)
    meta = dict(vid=clip.vid, raw_sha256=clip.digest, N=n, U=u, T=t, D=duration, width=width,
                centers=centers.tolist(), left_pad=np.maximum(0, width // 2 - centers).tolist(),
                right_pad=np.maximum(0, centers + width // 2 - len(wave)).tolist(),
                test_time=dict(rule="crop to annotated duration (as audio_1hz is read and as odd/wide always crop)",
                               overrun_seconds=n / SR - duration, tail_audit="not used; dev-test inference only"))
    if cache.ready(GROUP[group], clip.vid, meta):
        return None
    return wave, centers, meta


def run(vids, durations, cache):
    model = PortableM2D(str(CHECKPOINT), flat_features=True).cuda().eval()
    bulk_audio.plan = testtime_plan
    try:
        with bulk_audio.ThreadPoolExecutor(max_workers=3) as pool:
            stream = bulk_audio.prefetch([RAW], {v: durations[v] for v in vids}, 24, pool)
            while clips := list(bulk_audio.islice(stream, 12)):
                for group in ("odd", "wide"):
                    bulk_audio.extract_group(clips, group, cache, model, 64, {})
    finally:
        bulk_audio.plan = ORIGINAL_PLAN


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    labels = ROOT / "manifests/official_35fcbaf/castella_test_release.jsonl"
    records = map(json.loads, labels.read_text(encoding="utf8").splitlines())
    durations = {r["vid"]: r["duration"] for r in records}
    targets = sorted(v for v in durations if (RAW / f"{v}.wav").is_file()
                     and not (STORED / "audio_2s_1hz" / f"{v}.npz").exists())
    if not targets:
        return
    cache = TreeCache("m2d2025_f32_v1_testtime")
    run(targets, durations, cache)
    enc = fe.Columns()
    for v in targets:
        path = cache.receipts / "audio_2hz_odd" / f"{v}.json"
        meta = json.loads(path.read_text(encoding="utf8"))["source"]
        rec = {k: meta[k] for k in ("vid", "U", "N", "D", "T")}
        rec.update(wav=[RAW/f"{v}.wav"], raw=meta["raw_sha256"])
        _, wave = fe.W.decode(rec)
        cs = fe.W.centres(rec, "even")
        tokens = enc(wave, cs).astype(np.float16)
        assert tokens.shape == (len(cs), 7, 768) and np.isfinite(tokens).all()
        fe.save_tokens(ROOT / "assets/castella/fine160_testtime/even" / f"{v}.npz", tokens)


if __name__ == "__main__":
    main()
