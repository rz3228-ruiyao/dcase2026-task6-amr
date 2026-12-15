"""Apply a selected checkpoint without reading reference intervals."""
from pathlib import Path
import os
import numpy as np
import torch
from .fit import A, project_text, model_for, predict

def batcher(items):
    texts=project_text(items)
    ids={x['vid']:int(x['duration']) for x in items}
    assert all(ids[x['vid']]==x['duration'] for x in items)
    tt=max(ids.values())*7
    index={v:i for i,v in enumerate(ids)}
    bank=torch.zeros((len(ids),tt,768),device='cuda',dtype=torch.float16)
    for i,(v,dur) in enumerate(ids.items()):
        path=A/'fine160'/'even'/f'{v}.npz'
        if not path.is_file():
            extra = Path(os.environ.get('TEST_FINE_ROOT', A/'fine160_testtime'))
            path = extra/'even'/f'{v}.npz'
        with np.load(path) as f:
            a=f['tokens'][:dur]
            assert a.shape==(dur,7,768) and np.isfinite(a).all()
            bank[i,:dur*7].copy_(torch.from_numpy(a.reshape(-1,768)))
    tok=torch.arange(tt)
    centers=(tok//7+torch.minimum((tok%7+.5)*.16,torch.tensor(.98))).cuda()
    lens=[len(x['boxes']) for x in items]
    tlens=[len(t) for t in texts]
    def pad(xs): return torch.nn.utils.rnn.pad_sequence(xs,batch_first=True).cuda()
    def bounds(it):
        d=float(it['duration'])
        a=torch.tensor(it['boxes'],dtype=torch.float32).clamp(0,d)
        a[:,1]=torch.maximum(a[:,1],a[:,0])
        return a
    src=pad([x['source'].long() for x in items])
    box=pad([bounds(x) for x in items])
    tx=pad(texts)
    tp=(torch.arange(max(tlens))[None,:]>=torch.tensor(tlens)[:,None]).cuda()
    durations=torch.tensor([x['duration'] for x in items],device='cuda',dtype=torch.float32)
    idx=torch.tensor([index[x['vid']] for x in items],device='cuda')
    def batch(order):
        ix=torch.tensor(order,device='cuda')
        d=durations[ix]
        n=max(lens[j] for j in order)
        l=max(tlens[j] for j in order)
        t=max(ids[items[j]['vid']] for j in order)*7
        ft=centers[:t].expand(len(order),-1)
        return (src[ix,:n],box[ix,:n],d,tx[ix,:l],tp[ix,:l],bank[:,:t][idx[ix]].float(),ft,ft>=d[:,None]),None
    return batch


def refine(items, checkpoint):
    model = model_for('full')
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    boxes, _ = predict(model, items, batcher(items), 0, len(items))
    return {x['qid']: b for x,b in zip(items, boxes)}
