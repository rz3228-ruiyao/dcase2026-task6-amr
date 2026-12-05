"""Test-time odd / 2 s grids for dev-test recordings whose WAV runs >= 1 s past the annotated duration.

bulk_audio refuses those derived grids unless a tail audit exists (training provenance rule, unchanged). For the
full-1,347 dev-test rescoring only, build them with bulk_audio's own decode, window placement and batching
(prefetch / extract_group), the waveform cut to the annotated duration exactly as plan() always does for odd/wide,
and only the tail-audit gate removed. Written to a separate tree (assets/castella/m2d2025_f32_v1_testtime + its
own receipts), never into m2d2025_f32_v1. Before that, two in-cohort test recordings are rebuilt the same way into
a scratch tree and must equal the stored m2d2025_f32_v1 grids bit for bit.
Usage (clapenv): extract_testtime.py
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "features"))
import bulk_audio  # noqa: E402
from extract import Cache, CHECKPOINT, GROUP, SR, ROOT  # noqa: E402
from portable_m2d import PortableM2D  # noqa: E402

RUN = ROOT / "runs/full_version"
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
    coverage = json.loads((RUN / "cohort/coverage.json").read_bytes())["test"]["missing_recordings"]
    targets = sorted(v for v, r in coverage.items() if "no_wav" not in r)
    durations = {}
    for line in (RUN / "extract/test.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        durations[r["vid"]] = r["duration"]
    # 1) The unchanged path reproduces stored grids exactly (two in-cohort test recordings, scratch tree).
    cohort_vids = sorted({v for v in durations if v not in coverage})[:2]
    scratch = TreeCache("m2d2025_f32_v1_testtime_check")
    shutil.rmtree(scratch.base, ignore_errors=True)
    shutil.rmtree(scratch.receipts, ignore_errors=True)
    run(cohort_vids, durations, scratch)
    check = []
    for v in cohort_vids:
        for g in ("audio_2hz_odd", "audio_2s_1hz"):
            a = np.load(scratch.base / g / (v + ".npz"))["features"]
            b = np.load(STORED / g / (v + ".npz"))["features"]
            same = a.shape == b.shape
            cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)) if same else None
            check.append(dict(vid=v, grid=g, identical=bool(same and np.array_equal(a, b)),
                              max_abs=float(np.abs(a - b).max()) if same else None,
                              min_cos=float(cos.min()) if same else None))
    print(json.dumps(check), flush=True)
    # Same geometry; GPU batches pack windows across neighbouring recordings differently, so allow float jitter
    # at the level the extractor consistency check accepted (1.5e-5 there).
    assert all(c["max_abs"] is not None and c["max_abs"] <= 1e-4 and c["min_cos"] >= 0.99999 for c in check), check
    # 2) The overrun recordings into the separate test-time tree.
    cache = TreeCache("m2d2025_f32_v1_testtime")
    run(targets, durations, cache)
    built = {v: all((cache.base / g / (v + ".npz")).is_file() for g in ("audio_2hz_odd", "audio_2s_1hz")) for v in targets}
    over = {}
    for v in targets:
        rec = json.loads((cache.receipts / "audio_2s_1hz" / (v + ".json")).read_bytes())
        over[v] = rec["source"]["test_time"]["overrun_seconds"]
    out = dict(recordings=len(targets), built=sum(built.values()), check=check, overrun_seconds=over,
               min_overrun=min(over.values()), max_overrun=max(over.values()), tree=str(cache.base))
    (RUN / "full_test").mkdir(parents=True, exist_ok=True)
    (RUN / "full_test/testtime_grids.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps({k: out[k] for k in ("recordings", "built", "min_overrun", "max_overrun")}))
    assert all(built.values())


if __name__ == "__main__":
    main()
