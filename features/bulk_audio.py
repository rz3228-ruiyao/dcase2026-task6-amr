"""Prefetch decoded WAVs and encode full FP32 batches across recording boundaries."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

from extract import Cache, CHECKPOINT, GROUP, SR, publish, sha, sources
from timeline import tail_evidence
import librosa
import numpy as np
import torch
from portable_m2d import PortableM2D


@dataclass
class Clip:
    vid: str
    digest: str
    location: str
    duration: int
    wave: np.ndarray


def decode(item, durations):
    vid, raw, location = item
    wave, _ = librosa.load(io.BytesIO(raw), sr=SR, mono=True)
    return Clip(vid, hashlib.sha256(raw).hexdigest(), location, durations[vid], wave)


def prefetch(paths, durations, count, pool):
    source = iter(sources(paths, durations))
    pending = deque(pool.submit(decode, item, durations) for item in islice(source, count))
    while pending:
        result = pending.popleft().result()
        item = next(source, None)
        if item is not None:
            pending.append(pool.submit(decode, item, durations))
        yield result


def plan(clip, group, cache, acquisition_logs):
    n, duration = len(clip.wave), clip.duration
    u = min(n, int(SR*duration))
    t = u//SR
    width = 2*SR if group == "wide" else SR
    wave = clip.wave if group == "anchors" else clip.wave[:u]
    limit = n//SR if group == "anchors" else (t-1 if group=="odd" else t)
    centers = (np.arange(limit)*SR + (SR if group=="odd" else SR//2)).astype(np.int64)
    meta = dict(vid=clip.vid, raw_sha256=clip.digest, N=n, U=u, T=t, D=duration, width=width,
                centers=centers.tolist(), left_pad=np.maximum(0,width//2-centers).tolist(),
                right_pad=np.maximum(0,centers+width//2-len(wave)).tolist())
    if n<SR:
        if group!="anchors" or n<=200:
            return None
        meta.update(centers=[n/2],width=n,left_pad=[0],right_pad=[0])
    if group!="anchors" and abs(n/SR-duration)>=1:
        if not 1<=n/SR-duration<=1.05:
            return None
        audit_path = cache.receipts/"timeline"/(clip.vid+".json")
        new_log = acquisition_logs.get((clip.vid, clip.digest))
        if group=="odd" or not audit_path.is_file() or new_log is not None:
            anchor, receipt = cache.paths(GROUP["anchors"],clip.vid)
            record = json.loads(receipt.read_bytes())
            if record["sha256"]!=sha(anchor) or record["source"]["raw_sha256"]!=clip.digest:
                raise ValueError(f"tail source conflict {clip.vid}")
            evidence = tail_evidence(clip.vid,clip.location,clip.digest,duration,n,anchor,new_log)
            publish(audit_path,evidence,None)
        if not json.loads(audit_path.read_bytes())["accepted"]:
            return None
        meta["tail_audit_sha256"] = sha(audit_path)
    if cache.ready(GROUP[group],clip.vid,meta):
        return None
    return wave, centers, meta


def extract_group(clips, group, cache, model, batch, acquisition_logs):
    width = 2*SR if group=="wide" else SR
    buf = np.empty((batch,width), np.float32)
    filled, total = 0, 0
    destinations = []
    outputs = []

    def flush():
        values = model.encode_clap_audio(torch.from_numpy(buf[:filled]).to("cuda")).float().cpu().numpy()
        for array, first, count, source in destinations:
            array[first:first+count] = values[source:source+count]
        destinations.clear()

    for clip in clips:
        job = plan(clip,group,cache,acquisition_logs)
        if job is None:
            continue
        wave, centers, meta = job
        if len(wave)<SR:
            values = model.encode_clap_audio(torch.from_numpy(wave[None]).to("cuda")).cpu().float().numpy()
        else:
            values = np.empty((len(centers),768), np.float32)
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(wave,width//2), width)
            first = 0
            while first < len(centers):
                count = min(batch-filled, len(centers)-first)
                buf[filled:filled+count] = windows[centers[first:first+count]]
                destinations.append((values,first,count,filled))
                first += count
                filled += count
                if filled == batch:
                    flush()
                    filled = 0
        outputs.append((clip.vid,meta,values))
        total += len(values)
    if filled:
        flush()
    for vid,meta,values in outputs:
        cache.write(GROUP[group],vid,meta,values)
    return total


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("corpus",choices=("castella","clotho-moment"))
    parser.add_argument("--jsonl",type=Path,required=True)
    parser.add_argument("--audio",type=Path,nargs="+",required=True)
    parser.add_argument("--batch",type=int,default=64)
    parser.add_argument("--clip-block",type=int,default=12)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--groups", choices=tuple(GROUP), nargs="+",
                        help="Encode only these grids, in anchor-first order")
    parser.add_argument("--acquisition-ledger", type=Path, nargs="+", default=[],
                        help="Additional completed CASTELLA acquisition logs for tail verification")
    opt = parser.parse_args()
    if min(opt.batch,opt.clip_block,opt.workers)<1:
        parser.error("all batch sizes must be positive")
    acquisition_logs = {}
    for ledger in opt.acquisition_ledger:
        for line in ledger.read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            if record["status"] == "verified":
                wav = Path(record["path"])
                log = ledger.parent / ("yt-" + wav.parent.name) / (wav.stem + ".log")
                acquisition_logs[(wav.stem, record["sha256"])] = log
    start = perf_counter()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    durations = {}
    for line in opt.jsonl.read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        if durations.setdefault(row["vid"],row["duration"])!=row["duration"] or not 0<row["duration"]<=300:
            raise ValueError(f"invalid duration {row['vid']}")
    cache = Cache(opt.corpus,"cuda")
    model = PortableM2D(str(CHECKPOINT),flat_features=True).cuda().eval()
    groups = ("anchors","odd","wide") if opt.corpus=="castella" else ("anchors",)
    if opt.groups:
        if set(opt.groups) - set(groups):
            parser.error("requested grid is unsupported for this corpus")
        groups = tuple(group for group in groups if group in opt.groups)
    counts = dict.fromkeys(groups,0)
    processed = 0
    print("bulk_producer_sha256",sha(Path(__file__)),flush=True)
    with ThreadPoolExecutor(max_workers=opt.workers) as pool:
        stream = prefetch(opt.audio,durations,opt.clip_block*2,pool)
        while clips := list(islice(stream,opt.clip_block)):
            if len({c.vid for c in clips}) != len(clips):
                raise ValueError("duplicate recording ID within block")
            for group in groups:
                counts[group] += extract_group(clips,group,cache,model,opt.batch,acquisition_logs)
            processed += len(clips)
            elapsed = perf_counter()-start
            print(json.dumps(dict(clips=processed,windows=counts,elapsed_s=round(elapsed,3),
                                  windows_per_s=round(sum(counts.values())/elapsed,2))),flush=True)


if __name__=="__main__":
    main()
