"""CPU-only scoring after every frozen prediction has been sealed. No model selection."""
import math
import sys
from protocol import (REPO, OUT, DATA, OFFICIAL, DSEEDS, RSEEDS, digest, enter,
                      healthy, read, rows, status, write)
from receipts import receipt, cells

def verified(plan):
    expected = cells(plan)
    info = receipt('predictions_ready')
    assert set(info)==set(expected)
    official = rows(OFFICIAL)
    fallback = plan['fallback']
    paths = {}
    for k,(arm,d,r) in expected.items():
        m = info[k]
        assert (m['arm'],m['dseed'],m['rseed'])==(arm,d,r)
        path = OUT/'predictions'/f'{k}.json'
        assert digest(path)==m['sha256'], k
        pred = read(path)
        assert list(pred)==list(official)
        assert all(1<=len(s)<=10 and all(len(b)==3 and b[0]<=b[1] and
                   all(map(math.isfinite,b)) for b in s) for s in pred.values()), k
        if k=='A0':
            g = {q:pred[q] for q in fallback}
        assert all(pred[q]==g[q] for q in fallback), k
        paths[k] = path
    return official,info,paths

def calc(pred, gt, qids, masks, short):
    import numpy as np
    from standalone_eval.eval import compute_mr_ap
    from common import iou
    ov = [[max(iou(box,w) for w in gt[q]['relevant_windows']) for box in pred[q]] for q in qids]
    best = np.array([o[0] for o in ov])
    top = np.array([max(o) for o in ov])
    hits = (best>=.7).astype(float)
    out = {}
    for split,mask in masks.items():
        use = [q for q,keep in zip(qids,mask) if keep]
        sub = [dict(qid=q,pred_relevant_windows=pred[q]) for q in use]
        ap = compute_mr_ap(sub,[gt[q] for q in use],num_workers=1)['average']
        sm = mask & short
        out[split] = dict(first=int(hits[mask].sum()),r1_07_pct=100*float(hits[mask].mean()),
                          r1_05_pct=100*float((best[mask]>=.5).mean()),
                          r10_07_pct=100*float((top[mask]>=.7).mean()),
                          mean_iou=float(best[mask].mean()),map_pct=float(ap),
                          short_r1_07_pct=100*float(hits[sm].mean()),short_mean_iou=float(best[sm].mean()))
    return hits,out

def contrasts(cubes):
    a,b,c,d,e,f,g,h = [cubes[k] for k in ('A0','A1','B0','B1','C0','C1','C2','C3')]
    return {'A1-A0':b-a,'B1-B0':d-c,'C1-C0':f-e,'C2-C0':g-e,
            'C3-C1':h-f,'C3-C2':h-g,'C3-C0':h-e,'C3-C2-C1+C0':h-g-f+e,
            'C3-A0':h-a,'C3-A1':h-b,'C1-A1':f-b}

def paired(delta, mask, vids):
    import numpy as np
    avg = delta.mean(axis=(0,1))[mask]
    _,idx = np.unique(vids[mask],return_inverse=True)
    counts = np.bincount(idx)
    totals = np.bincount(idx,weights=avg)
    rng = np.random.default_rng(62026)
    samples = []
    for _ in range(10):
        draw = rng.integers(0,len(counts),size=(500,len(counts)))
        samples.extend(100*totals[draw].sum(1)/counts[draw].sum(1))
    per = 100*delta[:,:,mask].mean(axis=2)
    return dict(delta_pp=float(100*avg.mean()),cluster_ci95_pp=np.percentile(samples,[2.5,97.5]).tolist(),
                by_detector_pp=per.mean(axis=1).tolist(),paired_cells_pp=per.tolist(),
                wins_ties_losses=[int((per>0).sum()),int((per==0).sum()),int((per<0).sum())])

def summarize(info, scores, hits, masks, short, vids, plan):
    import numpy as np
    cubes, summary = {}, {}
    for arm in ('A0','A1','B0','B1','C0','C1','C2','C3'):
        ds = [None] if arm.startswith('A') else DSEEDS
        rs = RSEEDS if arm in ('A1','C1','C3') else [None]
        lookup = {(v['dseed'],v['rseed']):key for key,v in info.items() if v['arm']==arm}
        keys = [lookup[d,r] for d in ds for r in rs]
        assert len(keys)==len(lookup)
        cubes[arm] = np.stack([hits[k] for k in keys]).reshape(len(ds),len(rs),-1)
        entry = dict(detector_seeds=ds,reranker_seeds=rs,cells=len(keys))
        for split in masks:
            values = [scores[k][split] for k in keys]
            entry[split] = {m:float(np.mean([x[m] for x in values])) for m in values[0]}
            entry[split]['r1_07_by_detector_pct'] = (100*cubes[arm][:,:,masks[split]].mean((1,2))).tolist()
        summary[arm] = entry
    effects = contrasts(cubes)
    assert list(effects)==plan['contrasts']
    pairs = {}
    for split,mask in masks.items():
        for suffix,active in (('',mask),('_short',mask & short)):
            healthy()
            pairs[split+suffix] = dict(n=int(active.sum()),recordings=len(set(vids[active])),
                    effects={k:paired(v,active,vids) for k,v in effects.items()})
    return summary,pairs

def main():
    plan = enter('score_start',gpu=False)
    official,info,paths = verified(plan)
    # The devtest label file is opened only here, after validating all 97 files.
    gtfile = DATA/'manifests/official_35fcbaf/castella_test_release.jsonl'
    gt = rows(gtfile)
    assert set(gt)==set(official) and all(gt[q]['vid']==official[q]['vid'] for q in gt)
    sys.path[:0] = [str(REPO/'upstream/kaist/src'),str(REPO/'reranker')]
    import numpy as np
    qids = list(official)
    vids = np.array([official[q]['vid'] for q in qids])
    short = np.array([max(e-s for s,e in gt[q]['relevant_windows'])<=3 for q in qids])
    masks = dict(full=np.ones(len(qids),dtype=bool),common=np.array([q not in plan['fallback'] for q in qids]))
    assert masks['common'].sum()==1333 and (short & masks['common']).any()
    scores, hits = {}, {}
    for k,path in paths.items():
        healthy()
        assert digest(path)==info[k]['sha256']
        hits[k],scores[k] = calc(read(path),gt,qids,masks,short)
        status('scoring',model=k,done=len(scores),total=len(info))
    summary,pairs = summarize(info,scores,hits,masks,short,vids,plan)
    output = OUT/'results.json'
    write(output,dict(system=plan['system'],primary=plan['primary'],summary=summary,contrasts=pairs,
                      cells=info,per_run=scores,protocol=plan['protocol'],
                      uncertainty='95% recording bootstrap on query means, conditional on the fixed seeds. No multiplicity correction.'))
    write(OUT/'COMPLETE.json',dict(results=digest(output),score_code=digest(REPO/'devtest/score.py'),
          inputs=digest(OUT/'predictions_ready.json'),labels=digest(gtfile),n=len(qids),predictions=len(info)))
    status('complete',predictions=len(info),queries=len(qids))

if __name__=='__main__':
    main()
