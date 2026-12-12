"""Replay all relevant models on validation, then seal the paired test predictions."""
from route_protocol import *
import fit
from types import SimpleNamespace
import math

def rank_folder(s,d=None):
    if d is None: return BASE/'joint/runs'/f'E3_s{s}'
    if d=='original': return OLD/'runs'/f'KA_A_base_s{s}'
    if d in DETS: return BASE/'joint/runs'/f'E4_{d}_s{s}'
    assert d in PLAIN
    return GRID/'joint/runs'/f'refined_{d}_s{s}'

def models():
    v=read(GRID/'COMPLETE.json')
    assert v['training']==digest(GRID/'trained.json') and v['results']==digest(GRID/'results.json')
    assert v['plan']==digest(GRID/'plan.json') and v['code']==digest(HERE/'grid_metrics.py')
    trained()
    p=read(BASE/'COMPLETE.json')
    assert p['results']==digest(BASE/'results.json') and p['plan']==digest(BASE/'plan.json')
    assert all(digest(BASE/key)==sha for key,sha in p['receipts'].items())
    previous=read(PRIOR/'design.json')['models']
    hashes={}
    for s in SEEDS:
        root=BASE/'models'/f'D1_s{s}'
        done=read(root/'done.json')
        assert done['plan']==p['plan'] and done['seed']==s
        assert all(digest(root/k)==sha for k,sha in done['files'].items())
        hashes[root.name]=done['files']['best.pth']
        for d in ['original',None,*PLAIN,*DETS]:
            f=rank_folder(s,d)
            sha=digest(f/'best.pth')
            assert sha==read(f/'summary.json')['weights_sha256'] and read(f/'config.json')['seed']==s
            if d!='original':
                r=read(f/'receipt.json')
                assert sha==r['weights'] and r['scores']==digest(f/'val_scores.json')
                assert r['plan']==(v if d in PLAIN else p)['plan']
            else:
                assert sha==previous[f.name]['sha256']==p['code']['controls'][f.name]['weights']
                assert digest(f/'val_scores.json')==p['code']['controls'][f.name]['scores']
            hashes[f.name]=sha
    assert len(hashes)==108
    return dict(plan=digest(DEST/'plan.json'),validation=digest(GRID/'COMPLETE.json'),weights=hashes,
                predict=digest(HERE/'route_infer.py'),rank=digest(REPO/'devtest/rank.py'),
                score=digest(HERE/'route_score.py'))

def batcher(items,dev):
    # The legacy loader replaced targets with dummy values. No target is used here.
    texts=fit.project_text(items)
    ids={x['vid']:int(x['duration']) for x in items}
    assert len(ids)==(559 if dev else 172)
    assert all(ids[x['vid']]==x['duration'] for x in items)
    extra=read(PRIOR/'features.json')['files'] if dev else {}
    ref={} if dev else read(BASE/'fine.json')['audio']
    tt=max(ids.values())*7
    index={v:i for i,v in enumerate(ids)}
    bank=torch.zeros((len(ids),tt,768),device='cuda',dtype=torch.float16)
    hashes={}
    for i,(v,dur) in enumerate(ids.items()):
        if i%150==0:
            healthy()
            event('loading_audio',test=dev,done=i,total=len(ids))
        path=(PRIOR/'fine' if v in extra else A/'fine160')/'even'/f'{v}.npz'
        hashes[v]=digest(path)
        if v in extra: assert hashes[v]==extra[v]['even']
        if not dev: assert hashes[v]==ref[v]
        with np.load(path) as f:
            a=f['tokens'][:dur]
            assert a.shape==(dur,7,768) and np.isfinite(a).all()
            bank[i,:dur*7].copy_(torch.from_numpy(a.reshape(-1,768)))
    if dev:
        write(DEST/'audio_hashes.json',dict(audio=hashes,text=hashlib.sha256(torch.cat(texts).numpy().tobytes()).hexdigest()))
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

def refine(items,dev):
    batch=batcher(items,dev)
    updated={}
    for s in SEEDS:
        healthy()
        model=fit.model_for('D1')
        model.load_state_dict(torch.load(BASE/'models'/f'D1_s{s}'/'best.pth',map_location='cpu',weights_only=True))
        boxes,_=fit.predict(model,items,batch,0,len(items))
        updated[s]={x['qid']:b for x,b in zip(items,boxes)}
        if not dev: assert updated[s]==joint.refine_boxes('D1',s,'val')
        event('refined' if dev else 'val_refiner',done=len(updated),total=12)
    return updated

def rank(items,s,d):
    path=rank_folder(s,d)
    cfg=SimpleNamespace(**read(path/'config.json'))
    assert cfg.source_count in (None,3) and cfg.sources=='og'
    model=joint.train.ReRanker(256,cfg.d,cfg.layers,True,True,K=4,nsrc=3,E=6).cuda()
    model.load_state_dict(torch.load(path/'best.pth',map_location='cpu',weights_only=True))
    result=joint.train.predict(model,items,cfg,'cuda')
    assert len(result)==len(items) and all(len(a)==len(x['boxes']) and all(map(math.isfinite,a)) for x,a in zip(items,result))
    return result

def replay():
    val=load('val')
    updated=joint.rebuild('val',val,refine(val,False))
    drift={}
    for d in ['original',None,*PLAIN,*DETS]:
        if d in PLAIN+DETS: both=load('val','KA_'+d)
        for s in SEEDS:
            healthy()
            v=val if d=='original' else updated[s] if d is None else joint.join_rg(updated[s],val,both)
            f=rank_folder(s,d)
            if d!='original': assert read(f/'receipt.json')['input']['val']==joint.input_hash(v)
            orig=joint.checked_scores(f,v)
            scores=rank(v,s,d)
            assert all(np.argmax(a)==np.argmax(b) for a,b in zip(orig,scores))
            drift[f.name]=max(float(np.abs(np.subtract(a,b)).max()) for a,b in zip(orig,scores))
            assert drift[f.name]<=2e-4
        event('val_rankers',done=len(drift),total=96)
    write(DEST/'validation_replay.json',dict(refiners=12,rankers=drift))
    event('replay_ok',rankers=len(drift),refiners=12,max_drift=max(drift.values()))

def pools(items,updated):
    """Re-pool distinct intervals once across all seeds, using the original overlay."""
    index=legacy.rows(legacy.ARCHIVE/'index.jsonl')
    native={d:read(PRIOR/'detectors'/f'{d}.json') for d in PLAIN+DETS}
    out={k:[] for k in [None,*SEEDS,*PLAIN,*DETS]}
    cache={}
    for i,x in enumerate(items):
        if i%150==0:
            healthy()
            event('pooling',done=i,total=len(items))
        q,v=x['qid'],x['vid']
        if v not in cache:
            def feat(g):
                with np.load(legacy.OVER/g/f'{v}.npz') as z:
                    return joint.xin.unit(z['features'].astype(np.float32))
            cache.clear()
            cache[v]=(feat('audio_2s_1hz'),joint.xin.novelty(feat('audio_1hz')))
        rec=index[q]
        path=legacy.ARCHIVE/rec['file']
        assert rec['vid']==v and digest(path)==rec['sha256']
        with np.load(path) as z:
            memory=z['memory'][z['valid'].astype(bool)].astype(np.float32)
        boxes={None:x['boxes'],**{s:b[q] for s,b in updated.items()}}
        scores={}
        for d,arm in native.items():
            assert arm[q]['qid']==q and arm[q]['vid']==v
            rows=arm[q]['pred_relevant_windows']
            assert len(rows)==10 and all(a==int(a) and b==int(b) for a,b,_ in rows)
            boxes[d]=[[int(a),int(b)] for a,b,_ in rows]
            scores[d]=x['score'].new_tensor([r[2] for r in rows])
        distinct=list(dict.fromkeys(tuple(b) for bs in boxes.values() for b in bs))
        at={b:j for j,b in enumerate(distinct)}
        assert all(a<=b for a,b in distinct)
        data=joint.make_features(x,distinct,memory,cache)
        assert torch.isfinite(data['extra']).all() and not data['iou'].any()
        for k,bs in boxes.items():
            pos=torch.tensor([at[tuple(b)] for b in bs])
            view={a:t[pos] for a,t in data.items()}
            if k is None:
                assert all(torch.equal(view[a],x[a]) for a in ('segs','segmask','iou'))
            if k in native: view.update(source=x['source'].new_full((10,),2),score=scores[k])
            else: assert len(bs)==len(x['boxes'])
            out[k].append(dict(x,boxes=bs,**view))
    return out

def merge(left,right):
    out=[]
    for a,b in zip(left,right):
        assert a['qid']==b['qid'] and len(b['boxes'])==10
        out.append(dict(a,boxes=a['boxes']+b['boxes'],**{k:torch.cat([a[k],b[k]]) for k in joint.FIELDS}))
    return out

def generate(cfg,seal):
    official=legacy.rows(legacy.OFFICIAL)
    base=kr.inputs(legacy.MEM)
    original=kr.original(official,base)
    assert original==read(PRIOR/'predictions/A0.json')
    missing=set(cfg['split']['fallback'])
    qids=[q for q in official if q not in missing]
    assert len(qids)==1333
    items=[base[q] for q in qids]
    updated=refine(items,True)
    torch.cuda.empty_cache()
    p=pools(items,updated)
    hashes={}
    def save(name,predictions):
        healthy()
        assert name in cfg['cells'] and 'old' not in cfg['cells'][name] and name not in hashes
        assert list(predictions)==qids and all(1<=len(rows)<=10 for rows in predictions.values())
        full={q:(original[q] if q in missing else predictions[q]) for q in official}
        path=PRED/f'{name}.json'
        tmp=path.with_suffix('.json.part')
        tmp.write_text(json.dumps(full,allow_nan=False,separators=(',',':')),encoding='utf8')
        if path.exists():
            assert digest(tmp)==digest(path)
            tmp.unlink()
        else: tmp.replace(path)
        hashes[name]=digest(path)
    for s in SEEDS:
        z=p[s]
        b=updated[s]
        save(f'D1_s{s}',{q:[[*b[q][j],float(score)] for j,score in official[q]['ranked']['G'][:10]] for q in qids})
        old=rank(p[None],s,'original')
        stored=read(PRIOR/'predictions'/f'KA_A_base_s{s}.json')
        for q,boxes in kr.ordered(p[None],old).items():
            assert [a[:2] for a in boxes]==[a[:2] for a in stored[q]]
            assert np.max(np.abs(np.subtract(boxes,stored[q])))<=2e-4
        save(f'E1_s{s}',kr.ordered(z,old))
        save(f'E2_s{s}',kr.ordered(z,rank(z,s,'original')))
        save(f'E3_s{s}',kr.ordered(z,rank(z,s,None)))
        event('KAIST_controls',done=len(hashes),total=192)
    for ds,pair in zip(DSEEDS,PAIRS):
        for gate,d in enumerate(pair):
            raw=merge(p[None],p[d])
            orig=kr.ordered(raw,[x['score'].tolist() for x in raw])
            baseline=read(PRIOR/'predictions'/f'C{2*gate}_{d}.json')
            assert all(orig[q]==baseline[q] for q in qids)
            del raw
            for s in SEEDS:
                v=merge(p[s],p[d])
                save(f'{gate}10_d{ds}_s{s}',kr.ordered(v,[x['score'].tolist() for x in v]))
                save(f'{gate}11_d{ds}_s{s}',kr.ordered(v,rank(v,s,d)))
                if len(hashes)%6==0: event('grid_predictions',done=len(hashes),total=192)
    assert len(hashes)==192 and seal==models()
    for name,r in cfg['cells'].items():
        sha=digest(predict_path(name,r))
        if 'old' in r:
            assert r['old']==sha
            hashes[name]=sha
        else: assert hashes[name]==sha
    assert len(hashes)==289
    write(DEST/'predictions_ready.json',dict(plan=seal['plan'],models=digest(DEST/'frozen_models.json'),
          replay=digest(DEST/'validation_replay.json'),features=digest(DEST/'audio_hashes.json'),hashes=hashes))
    event('predictions_ready',total=289,new=192)

def main():
    cfg=enter('inference',gpu=True)
    assert not (DEST/'predictions_ready.json').exists()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    seal=models()
    frozen=DEST/'frozen_models.json'
    if frozen.exists(): assert read(frozen)==seal
    else: write(frozen,seal)
    event('weights_verified',count=len(seal['weights']))
    replay()
    generate(cfg,seal)

if __name__=='__main__': main()
