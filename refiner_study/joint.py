"""Cohort-matched KAIST + refiner and C3 + refiner experiments, validation only."""
from study import *
from types import SimpleNamespace
import contextlib,math
import numpy as np
import torch
# train_and_eval prepends the upstream KAIST checkout, which also has a train.py.
sys.path.insert(0,str(REPO/'reranker'))
import build, train, xin
assert Path(train.__file__).resolve()==REPO/'reranker/train.py'
from common import ARCHIVES,iou,hit
from frozen_kaist import RELEASE
RR=OUT/'joint'
FIELDS=('segs','segmask','extra','iou','score','source')

def refine_boxes(arm,seed,sp):
    assert sp in SIZES
    p=OUT/'models'/f'{arm}_s{seed}'
    done=read(p/'done.json')
    assert done['arm']==arm and done['seed']==seed and done['plan']==digest(OUT/'plan.json')
    assert digest(p/'best.pth')==done['files']['best.pth']
    assert digest(p/f'{sp}.json')==done['files'][f'{sp}.json']
    return read(p/f'{sp}.json')

def make_features(it,boxes,memory,cache):
    vec,mask=zip(*(build.segments(memory,b,it['duration'],2.) for b in boxes))
    return dict(segs=torch.from_numpy(np.stack(vec)).half(),segmask=torch.tensor(mask),
                extra=xin.sem_extra(dict(it,boxes=boxes),cache),
                iou=torch.tensor([max(iou(b,w) for w in it['windows']) for b in boxes]))

def rebuild(sp,base,variants,progress=False):
    """Pool each distinct box once per query, including a replay of the unmodified boxes."""
    assert sp in SIZES and all(list(b)==[x['qid'] for x in base] for b in variants.values())
    archive=ARCHIVES[sp]
    assert digest(archive/'index.jsonl')==RELEASE[sp][1]
    idx={e['qid']:e for e in map(json.loads,(archive/'index.jsonl').read_text('utf8').splitlines())}
    out={s:[] for s in variants}
    cache={}
    for k,x in enumerate(base):
        if k%250==0 and progress:
            healthy()
            event('rebuild',split=sp,done=k,total=len(base))
        q=x['qid']
        r=idx[q]
        assert r['vid']==x['vid'] and digest(archive/r['file'])==r['sha256']
        with np.load(archive/r['file']) as f:
            memory=f['memory'][f['valid'].astype(bool)].astype(np.float32)
        sets=[x['boxes']]+[b[q] for b in variants.values()]
        n=len(sets[0])
        assert all(len(bs)==n for bs in sets)
        distinct=list(dict.fromkeys(tuple(b) for bs in sets for b in bs))
        assert all(a<=b for a,b in distinct)
        at={b:i for i,b in enumerate(distinct)}
        feats=make_features(x,distinct,memory,cache)
        def slice_features(bs):
            ids=torch.tensor([at[tuple(b)] for b in bs])
            return {key:t[ids] for key,t in feats.items()}
        orig=slice_features(x['boxes'])
        for key in ('segs','segmask','iou'):
            assert torch.equal(orig[key],x[key]),(key,q)
        torch.testing.assert_close(orig['extra'],x['extra'],atol=2e-5,rtol=1e-5)
        for s,b in variants.items():
            boxes=b[q]
            out[s].append(dict(x,boxes=boxes,**slice_features(boxes)))
    return out

def join_rg(refined,orig,rg):
    """Preserve source 2 and all native scores, replacing only KAIST ROI-derived fields."""
    assert len(rg)==len(orig)==len(refined)
    result=[]
    for z,x,y in zip(refined,orig,rg):
        n=len(x['boxes'])
        assert x['qid']==y['qid']==z['qid'] and x['vid']==y['vid']==z['vid']
        assert x['windows']==y['windows'] and x['boxes']==y['boxes'][:n]
        assert len(y['boxes'])==n+10 and (y['source'][n:]==2).all()
        assert torch.equal(y['text'],x['text'])
        assert all(torch.equal(y[k][:n],x[k]) for k in ('segs','segmask','iou','score','source'))
        fields={k:torch.cat([z[k],y[k][n:]]) for k in FIELDS}
        assert torch.equal(fields['score'],y['score']) and torch.equal(fields['source'],y['source'])
        result.append(dict(y,boxes=z['boxes']+y['boxes'][n:],**fields))
    return result

def checked_scores(folder,val):
    cfg=read(folder/'config.json')
    saved=read(folder/'summary.json')
    preds=read(folder/'val_scores.json')
    assert cfg['pointwise'] and cfg['epochs']==20 and cfg['batch']==32 and not cfg['final']
    assert cfg['code_sha256']==digest(REPO/'reranker/train.py')
    assert saved['weights_sha256']==digest(folder/'best.pth')
    assert saved['best_epoch']==preds['epoch'] and saved['train_queries']==2069
    assert preds['qids']==[x['qid'] for x in val]
    scores=preds['scores']
    check_shape(val,scores)
    assert sum(hit(x['boxes'][int(np.argmax(s))],x['windows']) for x,s in zip(val,scores))==saved['val']['first']
    return scores

def check_shape(val,scores):
    assert len(scores)==len(val)==341
    assert all(len(s)==len(x['boxes']) and all(map(math.isfinite,s)) for x,s in zip(val,scores))

def frozen(seed,orig,new):
    folder=OLD/'runs'/f'KA_A_base_s{seed}'
    e1=checked_scores(folder,orig)
    cfg=SimpleNamespace(**read(folder/'config.json'))
    assert cfg.seed==seed and cfg.inputs=='KA_A_base'
    model=train.ReRanker(256,cfg.d,cfg.layers,True,True,K=4,nsrc=3,E=6).cuda()
    model.load_state_dict(torch.load(folder/'best.pth',weights_only=True,map_location='cpu'))
    replay=train.predict(model,orig,cfg,'cuda')
    for a,b in zip(e1,replay):
        assert np.argmax(a)==np.argmax(b) and np.max(np.abs(np.subtract(a,b)))<2e-4
    e2=train.predict(model,new,cfg,'cuda')
    check_shape(new,e2)
    return dict(E1=e1,E2=e2)

def input_hash(items):
    h=hashlib.sha256()
    for x in items:
        h.update(json.dumps([x['qid'],x['vid'],x['duration'],x['boxes'],x['windows']]).encode())
        for k in FIELDS+('text',):
            h.update(x[k].contiguous().numpy().tobytes())
    return h.hexdigest()

def retrain(name,seed,arms):
    folder=RR/'runs'/name
    val=arms['val']
    fingerprint={sp:input_hash(rows) for sp,rows in arms.items()}
    if (folder/'receipt.json').exists():
        assert read(folder/'receipt.json')['input']==fingerprint
        return checked_scores(folder,val)
    if folder.exists():
        folder.rename(folder.with_name(name+'_partial_'+str(time.time_ns())))
    assert len(arms['train'])==2069 and len(val)==341
    assert not {x['vid'] for x in val}&{x['vid'] for x in arms['train']}
    healthy()
    event('rerank_fit',run=name)
    t=time.monotonic()
    prev=(train.RUN,train.load,sys.argv)
    def data(feature,w,split,sources,prefix):
        assert feature=='memory' and sources=='og' and prefix==name and split in SIZES
        return arms[split]
    try:
        train.RUN,train.load=RR,data
        sys.argv=['train.py','--name',name,'--seed',str(seed),'--epochs','20','--batch','32',
                  '--inputs',name,'--pointwise','--source-count','3']
        with (OUT/'logs'/f'{name}.log').open('a',encoding='utf8') as log, contextlib.redirect_stdout(log):
            train.main()
    finally:
        train.RUN,train.load,sys.argv=prev
    scores=checked_scores(folder,val)
    summary=read(folder/'summary.json')
    curve=[json.loads(l) for l in (folder/'curve.jsonl').read_text('utf8').splitlines()]
    assert len(curve)==20 and all(math.isfinite(r['loss']) for r in curve)
    assert max(curve,key=lambda e:e['first'])['epoch']==summary['best_epoch']
    write(folder/'receipt.json',dict(input=fingerprint,scores=digest(folder/'val_scores.json'),
                                  weights=summary['weights_sha256'],seed=seed,plan=digest(OUT/'plan.json')))
    event('rerank_complete',run=name,seconds=round(time.monotonic()-t,2),first=summary['val']['first'])
    return scores

def seal(name,val,scores):
    check_shape(val,scores)
    f=RR/'scores'/f'{name}.json'
    write(f,dict(qids=[x['qid'] for x in val],scores=scores))
    return digest(f)

def run():
    event('joint_start')
    old={sp:load(sp) for sp in SIZES}
    updated={sp:rebuild(sp,old[sp],{s:refine_boxes('D1',s,sp) for s in SEEDS},True) for sp in SIZES}
    hashes={}
    for seed in SEEDS:
        healthy()
        v=updated['val'][seed]
        for arm,scores in frozen(seed,old['val'],v).items():
            hashes[f'{arm}_s{seed}']=seal(f'{arm}_s{seed}',v,scores)
    event('frozen_complete',arms=['E1','E2'],seeds=12)
    for seed in SEEDS:
        name=f'E3_s{seed}'
        inputs={sp:updated[sp][seed] for sp in SIZES}
        hashes[name]=seal(name,inputs['val'],retrain(name,seed,inputs))
    event('arm_complete',arm='E3',count=12)
    for det in DETS:
        rg={sp:load(sp,'KA_'+det) for sp in SIZES}
        for seed in SEEDS:
            name=f'E4_{det}_s{seed}'
            inputs={sp:join_rg(updated[sp][seed],old[sp],rg[sp]) for sp in SIZES}
            hashes[name]=seal(name,inputs['val'],retrain(name,seed,inputs))
    assert len(hashes)==72
    write(RR/'sealed.json',dict(scores=hashes,plan=digest(OUT/'plan.json')))
    event('arm_complete',arm='E4',count=36)
