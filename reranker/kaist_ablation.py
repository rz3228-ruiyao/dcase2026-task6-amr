"""KAIST-only development pools. Source 2 is always excluded."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from common import RUN,ARCHIVES,digest,lines
from build import segments
from frozen_kaist import save, RELEASE, SIZES

def build(root,s):
    torch.set_num_threads(1)
    folder=root/'inputs'
    path=folder/f'KA_K2023_{s}.pt'
    meta=json.loads(path.with_suffix('.json').read_text('utf8'))
    assert digest(path)==meta['sha256'] and meta['base_sha256']==RELEASE[s][0]
    data=torch.load(path,weights_only=False)
    assert len(data)==SIZES[s]
    def select(x,mask):
        idx=mask.nonzero().flatten()
        assert len(idx)
        return dict(x,boxes=[x['boxes'][i] for i in idx.tolist()],
                    **{k:x[k][idx] for k in ('score','source','segs','segmask','iou','extra')})
    base=[select(x,x['source']<2) for x in data]
    del data
    def emit(tag,rows):
        assert len(rows)==len(base)
        for a,b in zip(base,rows):
            assert a['qid']==b['qid'] and b['source'].max()<2
            assert b['segs'].shape[:2]==(len(b['boxes']),4)
            assert torch.isfinite(b['segs']).all()
        save(rows,folder,'KA_A_'+tag,s,dict(split=s,variant=tag,folds=0,parent=meta['sha256'],builder=digest(__file__)))
    emit('base',base)
    emit('zero6',[dict(x,extra=torch.zeros_like(x['extra'])) for x in base])
    emit('inside',[dict(x,segmask=x['segmask'] & torch.tensor([True,False,False,False])) for x in base])
    for i,k in enumerate(['decoder','saliency']):
        emit(k,[select(x,x['source']==i) for x in base])
    for tag in ['m2d','both']:
        p=RUN/'inputs'/f'{tag}_w2.0_{s}.pt'
        assert digest(p)==json.loads((p.parent/f'{tag}_w2.0_manifest.json').read_text('utf8'))['splits'][s]['sha256']
        alt={x['qid']:x for x in torch.load(p,weights_only=False)}
        rows=[]
        for x in base:
            y=alt[x['qid']]
            assert x['boxes']==y['boxes'] and all(torch.equal(x[k],y[k]) for k in ['source','score','iou','text','segmask'])
            rows.append(dict(x,segs=y['segs']))
        emit(tag,rows)
        del alt,rows
    idx=ARCHIVES[s]/'index.jsonl'
    assert digest(idx)==RELEASE[s][1]
    index={r['qid']:r for r in lines(idx)}
    widths={1:[],4:[]}
    for x in base:
        row=index[x['qid']]
        p=idx.parent/row['file']
        assert digest(p)==row['sha256']
        with np.load(p) as z:
            mem=z['memory'][z['valid'].astype(bool)].astype(np.float32)
        for w in widths:
            seg,mask=zip(*(segments(mem,b,x['duration'],w) for b in x['boxes']))
            widths[w].append(dict(x,segs=torch.from_numpy(np.stack(seg)).half(),segmask=torch.tensor(mask)))
    for w,rows in widths.items():
        emit('w'+str(w),rows)
if __name__=='__main__':
    for split in ('val','train'):
        build(Path(sys.argv[1]),split)
