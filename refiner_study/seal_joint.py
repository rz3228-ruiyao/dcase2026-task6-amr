"""Validate the original paired controls and seal the two delayed imports for queue_study."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES']=''
import fit
from analyse_refiner import *

def main():
    torch.set_num_threads(1)
    plan=read(OUT/'plan.json')
    assert plan['split']==SIZES and plan['seeds']==SEEDS and plan['detectors']==DETS
    assert all(digest(REPO/k)==v for k,v in plan['code'].items())
    assert digest(VAL)==plan['val_G'] and digest(KA)==plan['kaist']
    for path in HERE.glob('*.py'): compile(path.read_bytes(),str(path),'exec')
    val=load('val')
    order=g_order(val)
    base=metrics(val,[x['boxes'] for x in val],order)[1]
    assert base['first']==118 and round(base['r10_07']*341/100)==231
    record={}
    for tag,ds,expected in [('A1',['A_base'],47.17),('C3',DETS,48.22)]:
        counts=[]
        for det in ds:
            prefix='KA_'+det
            cells=load('val',prefix)
            for s in SEEDS:
                folder=OLD/'runs'/f'{prefix}_s{s}'
                scores=checked_scores(folder,cells)
                counts.append(sum(hit(x['boxes'][np.argmax(sc)],x['windows']) for x,sc in zip(cells,scores)))
                record[folder.name]=dict(scores=digest(folder/'val_scores.json'),weights=digest(folder/'best.pth'))
        print(tag,len(counts),float(np.mean(counts)*100/341))
        assert round(float(np.mean(counts)*100/341),2)==expected
    receipt={f:digest(HERE/f) for f in ('joint.py','analyse_refiner.py','queue_study.py')}
    receipt.update(plan=digest(OUT/'plan.json'),controls=record)
    p=OUT/'joint_ready.json'
    if p.exists(): assert read(p)==receipt
    else: write(p,receipt)
    print('joint checks passed',digest(p))

if __name__=='__main__':main()
