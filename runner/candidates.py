"""Keep decoder slots in native order, then append saliency intervals from the same detector."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

from detector_io import CONFIG, config, dataset, detector, prediction, prepare_batch_inputs, start_end_collate
from train_detector import apply_model
from controlled import PhysicalDetector, GridDataset
# Load only the released saliency function. The full upstream CLI imports
# submission and training dependencies that are not needed during export.
import ast
SOURCE = Path(__file__).resolve().parents[1] / "upstream/kaist/src/infer_saliency_reuse.py"

def upstream():
    source = ast.parse(SOURCE.read_text(encoding="utf8"))
    source.body = [n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=="saliency_to_proposals"]
    assert len(source.body)==1
    scope = {"torch":torch}
    exec(compile(source,str(SOURCE),"exec"),scope)
    return scope["saliency_to_proposals"]

saliency_to_proposals = upstream()

def quantize(x):
    return np.rint(np.asarray(x).astype(np.float32).clip(0,300)).astype(int).tolist()

def native_xy(x):
    return quantize([float(f"{v:.4f}") for v in x])

def saliency_windows(logit, mask, centers, duration, rate, proposal):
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


def candidate_row(meta, out, i, rate=1, released=False):
    duration = meta['duration']
    scores = out['pred_logits'][i].softmax(-1)[:, 0].float().cpu()
    spans = out['pred_spans'][i].float().cpu()
    assert len(scores) == 10
    # Released KAIST exports use its 300 s postprocessor. Retrained heads use the recording duration.
    row, _ = prediction(meta, spans, scores, torch.arange(10), 300 if released else duration)
    boxes = [b[:2] for b in row['pred_relevant_windows']]
    centers = out['centers'][i].cpu() if rate == 2 else None
    segments = saliency_windows(out['saliency_scores'][i].float().cpu(), out['audio_mask'][i].cpu(),
                                centers, duration, rate, saliency_to_proposals)
    return dict(qid=meta['qid'], vid=meta['vid'], duration=duration,
                boxes=boxes + [native_xy(s[:2]) for s in segments],
                scores=scores.tolist() + [float(s[2]) for s in segments])


@torch.inference_mode()

def export(run, split, device):
    cfg = json.loads((run / 'config.json').read_text('utf8'))
    assert cfg['exp'] in ('G1', 'G2R')
    rate = 2 if cfg['exp'] == 'G2R' else 1
    opt = config(CONFIG / 'B200_fixed.yml', device)
    ck = torch.load(run / 'best.pth', map_location='cpu', weights_only=True)
    native, _ = detector(opt)
    model = PhysicalDetector(native, rate)
    if cfg['variant']:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'detector'))
        import fine160_branch as gate
        gate.patch_dataset()
        model = gate.FineModel(model, gate.cfg())
        model.load_state_dict(ck['train_model'], strict=True)
    else:
        native.load_state_dict(ck['model'], strict=True)
    if cfg.get('triton') and device == 'cuda':
        from cuda_scan import install
        install(native)
    model.to(device).eval()
    ds = dataset(opt, split)
    index = {m['qid']: m for m in ds.data}
    ds.data = [index[q] for q in cfg['qids'][split]]
    grid = GridDataset(ds, cfg['exp'])
    rows = []
    for metas, data in torch.utils.data.DataLoader(grid, batch_size=16, collate_fn=start_end_collate):
        args, _ = prepare_batch_inputs(data, device)
        out = apply_model(model, args, metas, None, cfg['exp'])
        rows.extend(candidate_row(meta, out, i, rate) for i, meta in enumerate(metas))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Retrained detector directory')
    parser.add_argument('split', choices=('train', 'val'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    args = parser.parse_args()
    rows = export(args.run, args.split, args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, allow_nan=False), encoding='utf8')
