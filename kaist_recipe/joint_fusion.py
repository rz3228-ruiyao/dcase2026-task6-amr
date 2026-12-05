"""Five fixed readings of one checkpoint on its own time grid."""
from contextlib import contextmanager
import ast
import json
from pathlib import Path
import sys

import numpy as np
import torch

from remaining_stages import HERE, TASK, ROOT, RUN, COHORT, load
sys.path.insert(0, str(TASK / "runner"))
from detector_io import digest, hits70
import controlled
from priority_rank import original_head

OUT = RUN / "budget_20261122_0948/joint_fusion"
REFERENCE = TASK / "报告/04_IoU质量重排/显著性提案融合"
SOURCE = TASK / "upstream/kaist/src/infer_saliency_reuse.py"
ARMS = ("K","green_only","G","Q","QG")
TEST = RUN / "Q1_devtest_frozen_2023"


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),encoding="utf8")
    tmp.replace(path)


def lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf8") as f:
        for row in values:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def head(device):
    spec = load(RUN/"Q1Native/calibration_200.json")
    from detector_io import rebase   # data release: the stored checkpoint path is under the original root
    spec["model"] = rebase(spec["model"])
    assert spec["best_epoch"] == 9 and digest(spec["model"]) == spec["model_sha256"]
    with torch.random.fork_rng(devices=[]):
        model = original_head()
    model.load_state_dict(torch.load(spec["model"],map_location="cpu",weights_only=True)["model"])
    return model.requires_grad_(False).to(device).eval()


def upstream():
    source = ast.parse(SOURCE.read_text(encoding="utf8"))
    source.body = [n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=="saliency_to_proposals"]
    assert len(source.body)==1
    scope = {"torch":torch}
    exec(compile(source,str(SOURCE),"exec"),scope)
    return scope["saliency_to_proposals"]


def quantize(x):
    return np.rint(np.asarray(x).astype(np.float32).clip(0,300)).astype(int).tolist()


def native_xy(x):
    return quantize([float(f"{v:.4f}") for v in x])


def green_windows(logit, mask, centers, duration, rate, proposal):
    count = int(mask.sum())
    if not count or not mask[:count].all() or mask[count:].any():
        raise ValueError("Expected a non-empty, contiguous valid prefix")
    if rate==1:
        return proposal(logit,mask,duration,threshold=.5,top_k=10)
    # GridDataset has half-second centers at .5, 1, 1.5, ..., D-.5.
    # The end cells take the remainder up to 0 and D, as in its training TEF.
    center = centers[:count].numpy()
    edges = np.r_[0., (center[1:]+center[:-1])/2, float(duration)]
    runs = proposal(logit,mask,count,threshold=.5,top_k=10)
    return [[float(edges[int(a)]),float(edges[int(b)]),s] for a,b,s in runs]


def rankings(decoder, green):
    # Full-precision stable ties put orange first, followed by original slot/green order.
    orange = [(idx,p) for idx,_,_,p,_ in decoder]
    quality = [(idx,s) for idx,_,_,_,s in decoder]
    sal = [(10+i,w[2]) for i,w in enumerate(green)]
    def top(items):
        return sorted(items,key=lambda x:-x[1])[:10]
    return dict(K=top(orange),green_only=sal,G=top(orange+sal),Q=top(quality),QG=top(quality+sal))


def windows(record, arm):
    coords = {i:[a,b] for i,a,b,_,_ in record["decoder"]}
    coords.update({10+i:w[:2] for i,w in enumerate(record["green"])})
    ranks = ([(10+i,w[2]) for i,w in enumerate(record["green"])] if arm=="green_only" else record["ranked"][arm])
    return [coords[i]+[float(f"{s:.4f}")] for i,s in ranks]


@contextmanager
def capture():
    original = controlled.attend_crop
    batch = []
    def observe(cascade, h, spans, memory, centers, valid, duration):
        batch.append((h,memory,centers,valid))
        return original(cascade,h,spans,memory,centers,valid,duration)
    controlled.attend_crop = observe
    try:
        yield batch
    finally:
        controlled.attend_crop = original


def read_batch(out, captured, metas, rate, qhead, proposal):
    (h, memory, centers, valid), = captured
    cw = out["pred_spans"]
    duration = cw.new_tensor([r["duration"] for r in metas])
    xy = torch.stack((cw[...,0]-cw[...,1]/2,cw[...,0]+cw[...,1]/2),-1)*duration[:,None,None]
    left,right = xy.unbind(-1)
    def covers(a,b):
        return (a[:,:,None]<=centers[:,None]) & (centers[:,None]<b[:,:,None]) & valid[:,None].bool()
    inside = covers(left,right)
    outside = covers(left-10,right+10) & ~inside
    def pool(mask):
        return torch.bmm(mask.float(),memory).double()/mask.sum(-1,keepdim=True).clamp_min(1)
    z = (h+pool(inside)-pool(outside)).float()
    q = qhead(z).squeeze(-1).sigmoid()
    p = out["pred_logits"].softmax(-1)[...,0]
    values = torch.cat((xy,p[...,None],(p*q.sqrt())[...,None]),dim=-1).detach().cpu().numpy()
    sal = out["saliency_scores"].detach().cpu()
    valid, centers = valid.detach().cpu(), centers.detach().cpu()
    if not np.isfinite(values).all() or not sal.isfinite().all():
        raise FloatingPointError("Non-finite fusion input")
    result = []
    for j,meta in enumerate(metas):
        decoder = [[i,*native_xy(w[:2]),float(w[2]),float(w[3])] for i,w in enumerate(values[j])]
        rawgreen = green_windows(sal[j],valid[j],centers[j],meta["duration"],rate,proposal)
        green = [[*native_xy(w[:2]),w[2]] for w in rawgreen]
        if not green:
            raise ValueError(f"Empty green pool: {meta['qid']}")
        result.append(dict(qid=meta["qid"],vid=meta["vid"],decoder=decoder,green=green,
                           ranked=rankings(decoder,green)))
    return result, values


def fusion_hits(rows, truth):
    return sum(hits70({"pred_relevant_windows":windows(r,"QG")[:1]}, truth[r["qid"]])[0] for r in rows)

