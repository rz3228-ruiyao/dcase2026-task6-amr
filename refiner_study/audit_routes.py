"""Independent consistency checks for the released tables and matched comparisons."""
from pathlib import Path
import json
import hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
STORE=HERE.parents[1]/'task6_seedcheck'
def check(folder):
    root=STORE/folder
    def read(f):
        return json.loads((root/f).read_text(encoding='utf8'))
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    rec=read('COMPLETE.json')
    assert rec['results']==sha(root/'results.json') and rec['plan']==sha(root/'plan.json')
    plan=read('plan.json')
    r=read('results.json')
    assert r['plan']==rec['plan']
    test='inputs' in rec
    if test:
        assert rec['inputs']==sha(root/'predictions_ready.json')
        assert rec['report']==sha(root/'results.md') and rec['per_query']==sha(root/'per_query.npz')
        assert rec['score_code']==sha(HERE/'route_score.py') and rec['reproduced']==97
        assert rec['predictions']==289 and rec['added']==192
        ready=read('predictions_ready.json')
        assert ready['models']==sha(root/'frozen_models.json') and ready['plan']==rec['plan']
        for f,rhash in ready['hashes'].items():
            where=STORE/'paired_v2/devtest_C' if 'old' in plan['cells'][f] else root
            assert sha(where/'predictions'/f'{f}.json')==rhash
        prior=json.loads((STORE/'paired_v2/devtest_C/results.json').read_text(encoding='utf8'))
        assert len(prior['per_run'])==97 and all(r['per_run'][k]==v for k,v in prior['per_run'].items())
    else:
        assert rec['training']==sha(root/'trained.json') and rec['code']==sha(HERE/'grid_metrics.py')
    with np.load(root/'per_query.npz') as f:
        u={k:f[k] for k in f.files}
    n=1347 if test else 341
    assert len(set(u['qids']))==n and len(set(u['vids']))==(566 if test else 172)
    masks={'full':np.ones(n,bool),'common':u['common']} if test else {'all':np.ones(n,bool)}
    for split,mask in masks.items():
        summary=r['summary'][split] if test else r['summary']
        for k,meas in summary.items():
            a=u[k]
            assert np.isfinite(a).all() and a.shape[0]*a.shape[1]==meas['n']
            if test:
                assert (a[:,:,~u['common'],:]==u['A0'][:,:,~u['common'],:]).all()
            mean=a[:,:,mask,:4].mean((0,1,2))*[100,100,100,1]
            expected=[meas[nm] for nm in ('r1_07','r1_05','r10_07','mean_iou')]
            np.testing.assert_allclose(mean,expected,atol=1e-9,rtol=0)
            assert abs(a[:,:,mask&u['short'],0].mean()*100-meas['short_r1_07'])<1.e-9
        for use,group in [(mask,split),(u['short']&mask,split+'_short' if test else 'short')]:
            for pair in plan['contrasts']:
                k,j=pair.split('-')
                stats=r['effects'][group][pair]['first']
                change=(u[k][:,:,use,0]-u[j][:,:,use,0]).sum(2)
                assert abs(stats['pp']-100*change.mean()/use.sum())<1e-9
                assert [int((np.sign(change)==s).sum()) for s in (1,0,-1)]==stats['wins_ties_losses']
                if pair in ['011-101','111-101','111-011','111-110','D1-A0']:
                    # Recompute cluster intervals using recording-level totals in a loop.
                    ids=u['vids'][use]
                    values=(u[k][:,:,use,0]-u[j][:,:,use,0]).mean((0,1))
                    totals=np.array([(values[ids==v].sum(),(ids==v).sum()) for v in sorted(set(ids))])
                    rng=np.random.default_rng(62026)
                    samples=[]
                    for _ in range(20):
                        x=totals[rng.integers(len(totals),size=(250,len(totals)))].sum(1)
                        samples.extend((100*x[:,0]/x[:,1]).tolist())
                    np.testing.assert_allclose(stats['ci95'],np.quantile(samples,[.025,.975]),atol=1e-9,rtol=0)
    print(folder,'ok',n,'queries',rec['predictions'],'runs',len(plan['contrasts']),'contrasts',rec['results'])

if __name__=='__main__':
    check('route_grid_v1')
    check('route_devtest_v1')
