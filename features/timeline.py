"""Audit CASTELLA tail crops using acquisition provenance and independent NTHU anchors."""
import json
from pathlib import Path
import re

import numpy as np

from prepare import ROOT, sha


def tail_evidence(vid, wav_path, digest, duration, samples, anchors_path, acquisition_log=None):
    duration_int = int(duration)
    reference = ROOT / "assets/nthu_staging/castella/M2D_audio" / (vid + ".npz")
    wav = Path(wav_path)
    log = ROOT / "runs/acquisition" / ("yt-" + wav.parent.name) / (vid + ".log")
    current = ROOT / "runs/single_session/acquisition" / ("yt-" + wav.parent.name) / (vid + ".log")
    if current.is_file():
        log = current
    if acquisition_log is not None:
        log = acquisition_log
    audit = {"vid": vid, "raw_sha256": digest, "D": duration, "N": samples,
             "accepted": False, "policy": "castella-tail-nthu-v1"}
    if not (duration == duration_int and duration_int >= 6 and 1 <= samples/16000-duration <= 1.05):
        return audit
    if not all(path.is_file() for path in (reference, log, anchors_path)):
        return audit
    source_log = log.read_text(encoding="utf8", errors="replace")
    start = re.search(r"Duration: [\d:.]+, start: (-?[\d.]+),", source_log)
    ranged = f"[info] {vid}: Downloading 1 time ranges: 0.0-" in source_log
    if wav.stem != vid:
        return audit
    if ranged and start is not None and abs(float(start[1])) <= .05:
        source_start = float(start[1])
    else:
        # The acquisition script's native transport fetches the complete stream,
        # then uses ffmpeg -t 300 without a seek. Keep that provenance distinct.
        native = log.with_name(vid+".native.log")
        if not native.is_file():
            return audit
        log = native
        native_log = native.read_text(encoding="utf8",errors="replace")
        if (f"[info] {vid}: Downloading " not in native_log or " time ranges:" in native_log
                or f"[ExtractAudio] Destination: {wav}" not in native_log):
            return audit
        source_start = 0.0
        audit["transport"] = "full-stream-local-first-300s"
    with np.load(anchors_path) as z, np.load(reference) as ref:
        local, external = z["features"], ref["features"]
    if local.shape != (samples//16000, 768) or external.shape != (duration_int, 768):
        return audit
    local = local[:duration_int] / np.maximum(np.linalg.norm(local[:duration_int], axis=1, keepdims=True), 1e-12)
    external = external / np.maximum(np.linalg.norm(external, axis=1, keepdims=True), 1e-12)
    aligned = (local * external).sum(axis=1)
    interior = np.arange(2, duration_int-2)
    offsets = {str(k): float((local[interior] * external[interior+k]).sum(axis=1).mean())
               for k in (-2, -1, 0, 1, 2)}
    margin = offsets["0"] - max(v for k,v in offsets.items() if k != "0")
    audit.update(accepted=bool(aligned.min() >= .995 and margin >= .01),
                 nthu_sha256=sha(reference), acquisition_log_sha256=sha(log),
                 anchor_sha256=sha(anchors_path), source_start=source_start,
                 nthu_frames=len(external), aligned_min=float(aligned.min()),
                 aligned_mean=float(aligned.mean()), offset_means=offsets, margin=margin)
    return audit
