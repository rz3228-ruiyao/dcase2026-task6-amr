"""Validate the input builder and 84 checkpoints, or seal all fixed devtest predictions."""
import argparse
import math
import sys
from types import SimpleNamespace
from protocol import (REPO, TRAIN, OLD, OUT, OVER, OFFICIAL, ARCHIVE, MEM, DET,
                      detector, digest, enter, healthy, read, rows, status, write)
from receipts import begin, receipt, seal, cells

def inputs(path):
    import torch
    items = torch.load(path, map_location='cpu', weights_only=False)
    obj = {}
    for x in items:
        # The legacy .pt includes targets. Only copy model inputs. Dummy fields
        # satisfy combine() and collate(); predict() never passes them to the model.
        t = {k:x[k] for k in ('vid','qid','duration','boxes','score','source','segs','segmask','text')}
        t.update(windows=[[0.,0.]],iou=torch.zeros(len(t['boxes'])))
        obj[t['qid']] = t
    assert len(items)==len(obj)
    return obj

def pools(base, qids, archive, native, overlay):
    import numpy as np
    import xin, frozen_kaist as fk
    features, items = {}, []
    index = rows(archive/'index.jsonl')
    if native is not None:
        assert set(native)==set(qids)
    for i,q in enumerate(qids):
        if i%64==0:
            healthy()
        x = base[q]
        v = x['vid']
        if overlay and v not in features:
            def feat(grid):
                with np.load(OVER/grid/f'{v}.npz') as f:
                    return xin.unit(f['features'].astype(np.float32))
            features.clear()
            features[v] = (feat('audio_2s_1hz'),xin.novelty(feat('audio_1hz')))
        if native is None:
            items.append(dict(x,extra=xin.sem_extra(x,features)))
        else:
            rec = index[q]
            f = archive/rec['file']
            assert rec['vid']==v and digest(f)==rec['sha256'], q
            with np.load(f) as z:
                memory = z['memory'][z['valid'].astype(bool)].astype(np.float32)
            assert native[q]['qid']==q
            items.append(fk.combine(x,native[q],memory,features))
    return items

def replay_inputs(base, prefix, det):
    import torch, frozen_kaist as fk
    path = TRAIN/'inputs'/f'{prefix}_val.pt'
    meta = read(path.with_suffix('.json'))
    assert digest(path)==meta['sha256']
    stored = torch.load(path,map_location='cpu',weights_only=False)
    qids = [x['qid'] for x in stored]
    assert len(set(qids))==len(stored)==341
    native = None
    if det is not None:
        path = detector(det).parent/'cache'/f'{det}_val_native.jsonl'
        assert digest(path)==meta['native_sha256'] and meta['detector_sha256']==digest(detector(det)/'best.pth')
        native = rows(path)
    reb = pools(base,qids,fk.ARCHIVES['val'],native,False)
    for a,b in zip(reb,stored):
        assert all(a[k]==b[k] for k in ('qid','vid','duration','boxes'))
        for k in ('score','source','segs','segmask','text'):
            assert torch.equal(a[k],b[k]), (prefix,a['qid'],k)
        torch.testing.assert_close(a['extra'],b['extra'],rtol=1e-5,atol=2e-5)
    return reb

def infer(run, items):
    import train, torch
    folder = TRAIN/'runs'/run
    cfg = SimpleNamespace(**read(folder/'config.json'))
    assert cfg.source_count in (None,3) and cfg.sources=='og'
    model = train.ReRanker(256,cfg.d,cfg.layers,True,True,K=4,nsrc=3,E=6).to('cuda')
    model.load_state_dict(torch.load(folder/'best.pth',map_location='cpu',weights_only=True),strict=True)
    scores = train.predict(model,items,cfg,'cuda')
    assert len(scores)==len(items)
    assert all(len(s)==len(x['boxes']) and all(map(math.isfinite,s)) for s,x in zip(scores,items))
    return scores

def replay(run, job, items, scores):
    import numpy as np
    ref = read(TRAIN/'runs'/run/'val_scores.json')
    assert ref['epoch']==job['epoch'] and ref['qids']==[x['qid'] for x in items]
    assert len(ref['scores'])==len(scores)==341
    drift = 0.
    for a,b in zip(scores,ref['scores']):
        assert len(a)==len(b) and np.argmax(a)==np.argmax(b), run
        delta = float(np.abs(np.asarray(a)-b).max())
        assert delta<=2e-4, (run,delta)
        drift = max(drift,delta)
    return dict(n=len(items),max_logit_delta=drift)

def original(official, base):
    import torch
    assert len(base)==1347 and set(official)==set(base)
    g = {}
    for q,r in official.items():
        x = base[q]
        decoder = sorted(r['decoder'])
        assert [z[0] for z in decoder]==list(range(10))
        pool = [z[1:4] for z in decoder]+[z[:3] for z in r['green']]
        assert x['vid']==r['vid'] and x['boxes']==[z[:2] for z in pool], q
        assert x['source'].tolist()==[0]*10+[1]*len(r['green'])
        torch.testing.assert_close(x['score'],x['score'].new_tensor([z[2] for z in pool]),rtol=0,atol=2e-4)
        g[q] = [[*pool[k][:2],s] for k,s in r['ranked']['G'][:10]]
        assert len(g[q])==10
    return g

def ordered(items, scores):
    assert len(items)==len(scores)
    out = {}
    for x,s in zip(items,scores):
        boxes = x['boxes']
        assert len(boxes)==len(s) and all(map(math.isfinite,s))
        top, seen = [], set()
        for j in sorted(range(len(s)),key=lambda j:-s[j]):
            box = tuple(boxes[j])
            if box in seen:
                continue
            seen.add(box)
            top.append([*box,float(s[j])])
            if len(top)==10:
                break
        out[x['qid']] = top
    return out

def main(check):
    stage = 'rank_check' if check else 'predictions_ready'
    plan = enter(stage+'_start')
    begin(stage)
    sys.path.insert(0,str(REPO/'reranker'))
    import torch, frozen_kaist as fk
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    jobs = plan['models']
    expected, result, checks = cells(plan), {}, {}
    if check:
        path = OLD/'inputs/memory_w2.0_val.pt'
        assert (digest(path),digest(fk.ARCHIVES['val']/'index.jsonl'))==fk.RELEASE['val']
        base = inputs(path)
    else:
        refs = receipt('detectors_ready')
        assert set(refs)==set(DET)
        official = rows(OFFICIAL)
        missing = set(plan['fallback'])
        base = inputs(MEM)
        g = original(official,base)
        qids = [q for q in official if q not in missing]
        assert len(qids)==1333
        def save(key, values):
            healthy()
            assert key not in result and set(values)==set(qids)
            full = {q:(g[q] if q in missing else values[q]) for q in official}
            assert all(0<len(s)<=10 for s in full.values())
            path = OUT/'predictions'/f'{key}.json'
            write(path,full)
            arm,d,r = expected[key]
            result[key] = dict(arm=arm,dseed=d,rseed=r,sha256=digest(path))
        save('A0',{q:g[q] for q in qids})
    done = 0
    for det in (None,*DET):
        healthy()
        group = [(run,j) for run,j in jobs.items() if j['det']==det]
        assert len(group)==12 and len({j['prefix'] for _,j in group})==1
        prefix = group[0][1]['prefix']
        status(stage+'_pool',prefix=prefix,done=done,total=len(jobs))
        if check:
            items = replay_inputs(base,prefix,det)
        else:
            native = None
            if det is not None:
                path = OUT/'detectors'/f'{det}.json'
                assert digest(path)==refs[det]['sha256']
                native = read(path)
                b,c = ('B0','C0') if DET[det][0]=='R' else ('B1','C2')
                save(b+'_'+det,{q:x['pred_relevant_windows'] for q,x in native.items()})
            items = pools(base,qids,ARCHIVE,native,True)
            if det is not None:
                save(c+'_'+det,ordered(items,[x['score'].tolist() for x in items]))
        for run,job in group:
            healthy()
            scores = infer(run,items)
            if check:
                checks[run] = replay(run,job,items,scores)
            else:
                save(run,ordered(items,scores))
            done += 1
            status(stage+'_running',model=run,done=done,total=len(jobs))
        del items
    assert done==84 and (set(checks)==set(jobs) if check else set(result)==set(expected))
    seal(stage,checks if check else result)
    status(stage,done=done,predictions=len(result))

if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict',action='store_true')
    main(cli.parse_args().check)
