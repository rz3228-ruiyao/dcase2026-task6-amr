"""Re-run the sealed validation analysis only, in a fresh CPU process."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from study import *
import msvcrt

def main():
    with (OUT/'owner.lock').open('r+b') as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        assert not (OUT/'COMPLETE.json').exists()
        healthy()
        receipt=read(OUT/'joint_ready.json')
        plan=digest(OUT/'plan.json')
        assert receipt['plan']==plan
        assert all(digest(HERE/k)==receipt[k] for k in ('analyse_refiner.py','joint.py','queue_study.py'))
        assert all(digest(REPO/k)==v for k,v in read(OUT/'plan.json')['code'].items())
        for name,checks in receipt['controls'].items():
            p=OLD/'runs'/name
            assert digest(p/'best.pth')==checks['weights'] and digest(p/'val_scores.json')==checks['scores']
        event('analysis_recovery',cpu_only=True)
        paths=[]
        for a in ARMS:
            for s in SEEDS:
                p=OUT/'models'/f'{a}_s{s}'
                r=read(p/'done.json')
                assert r['plan']==plan and r['arm']==a and r['seed']==s
                assert all(digest(p/k)==v for k,v in r['files'].items())
                assert len(read(p/'curve.json'))==15
                paths.append(p/'done.json')
        sealed=read(OUT/'joint/sealed.json')
        assert len(sealed['scores'])==72 and sealed['plan']==plan
        for n,v in sealed['scores'].items():
            assert digest(OUT/'joint/scores'/(n+'.json'))==v
        for s in SEEDS:
            for name in [f'E3_s{s}']+[f'E4_{d}_s{s}' for d in DETS]:
                p=OUT/'joint/runs'/name
                r=read(p/'receipt.json')
                assert r['seed']==s and r['plan']==plan and digest(p/'best.pth')==r['weights']
                assert digest(p/'val_scores.json')==r['scores']
                paths.append(p/'receipt.json')
        assert len(paths)==144
        import analyse_refiner, torch, numpy as np
        torch.set_num_threads(1)
        analyse_refiner.report(True)
        result=read(OUT/'results.json')
        original=read(OUT/'joint_results.json')
        for k in ('summary','per_run','contrasts'):
            assert all(result[k][name]==data for name,data in original[k].items()),k
        with np.load(OUT/'joint_results_per_query.npz') as before,np.load(OUT/'results_per_query.npz') as after:
            assert all(np.array_equal(before[k],after[k]) for k in before.files)
            for k,d in result['summary'].items():
                assert np.isclose(100*after[k][...,0].mean(),d['r1_07'])
        assert len(result['summary'])==15 and len(result['contrasts'])==16
        write(OUT/'COMPLETE.json',dict(plan=plan,code=receipt,results=digest(OUT/'results.json'),refiners=96,rerankers=48,
            recovery='fresh CPU analysis, sealed inputs, joint results identical',script=digest(__file__),
            receipts={str(p.relative_to(OUT)):digest(p) for p in paths}))
        event('complete',refiners=96,rerankers=48,analysis='cpu_recovery',joint_equal=True)
if __name__=='__main__':
    main()
