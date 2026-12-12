"""Train/validation only. One GPU owner. All mutable data live outside git."""
import datetime, os, sys, json, hashlib, shutil, time, atexit
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=HERE.parent
ROOT=REPO.parent
PAIR=ROOT/'task6_seedcheck/paired_v2'
OLD=PAIR/'runs/rerank_v2'
OUT=PAIR.parent/'refiner_v1'
D=Path(os.environ.get('DCASE_ROOT','D:/DCASE2026_Task6'))
A=D/'assets/castella'
LOCK=ROOT/'experiments/dcase2025_task1/shared/GPU_BUSY'
KA=ROOT/'experiments/dcase2026_task6/upstream/kaist/checkpoints/system3_seed2023.pth'
VAL=D/'runs/full_combination/released/val/predictions.jsonl'
SEEDS=[2023,42,17,7,99,123,11,13,19,29,31,37]
DETS=['F160g','F160gs42','F160gs17']
SIZES={'train':2069,'val':341}
HASH={'train':'4b920b00dcdd42253e7bbf2c9d87015d64e94ab3888df88ad1276c25409bc441',
      'val':'89e973103288317b6cf30c4b0676822e75c7a102b56927bfa4fe612e4896124b'}
ARMS={'D1':'full','D2':'narrow only','D3':'wide only','D4':'omit both explicit differences',
      'D5':'zero text attention output','D6':'1 Hz repeated at fine positions',
      'D7':'gIoU + 5 L1 only','D8':'CE only'}
os.environ.update(DCASE_ROOT=str(D),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                  HF_HUB_OFFLINE='1',CUDA_CACHE_PATH=str(OUT/'cuda'),TMP=str(OUT/'tmp'),TEMP=str(OUT/'tmp'))
sys.path[:0]=[str(REPO/'dualscale_refiner'),str(REPO/'reranker'),str(REPO/'upstream/kaist/src')]
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text('utf-8-sig'))
def write(p,v):
    p=Path(p)
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
    for i in range(50):
        try: tmp.replace(p); return
        except PermissionError: time.sleep(.1)
    tmp.replace(p)
def event(stage,**kw):
    e=dict(time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),pid=os.getpid(),stage=stage,**kw)
    write(OUT/'status.json',e)
    line=json.dumps(e,ensure_ascii=False)
    with (OUT/'events.jsonl').open('a',encoding='utf8') as f: f.write(line+'\n')
    print(line,flush=True)
def healthy():
    if any((f/'STOP_REQUESTED').exists() for f in (OUT,PAIR,OLD,OLD/'xfit',D/'runs/rerank_v2',D/'runs/rerank_v2/xfit')):
        raise RuntimeError('STOP_REQUESTED')
    if shutil.disk_usage(OUT).free<8*2**30: raise RuntimeError('low disk space')
def acquire():
    import msvcrt
    if not __debug__: raise ValueError('assertions required')
    for x in ['tmp','cuda','logs']: (OUT/x).mkdir(parents=True,exist_ok=True)
    f=(OUT/'owner.lock').open('a+b')
    f.seek(0)
    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    atexit.register(f.close)
    healthy()
    if (OUT/'COMPLETE.json').exists(): raise RuntimeError('completed')
    LOCK.mkdir()
    token=f'Task6 refiner_v1 {os.getpid()}'
    owner=LOCK/'owner.txt'
    owner.write_text(token,encoding='utf8')
    def release():
        if owner.is_file() and owner.read_text('utf8')==token:
            owner.unlink()
            LOCK.rmdir()
    atexit.register(release)
def load(sp,prefix='KA_A_base'):
    import torch
    assert sp in SIZES
    path=OLD/'inputs'/f'{prefix}_{sp}.pt'
    meta=read(path.with_suffix('.json'))
    assert digest(path)==meta['sha256'] and meta['count']==SIZES[sp]
    if prefix=='KA_A_base': assert meta['sha256']==HASH[sp]
    data=torch.load(path,weights_only=False,map_location='cpu')
    assert len(data)==len({x['qid'] for x in data})==SIZES[sp]
    return data
def g_order(val):
    pool={x['qid']:x for x in map(json.loads,VAL.read_text('utf8').splitlines())}
    result=[]
    for x in val:
        y=pool[x['qid']]
        assert y['vid']==x['vid']
        assert x['boxes']==[b[1:3] for b in sorted(y['decoder'])]+[b[:2] for b in y['green']]
        result.append(y['ranked']['G'][:10])
    return result
def freeze():
    files=[HERE/'study.py',HERE/'fit.py',REPO/'dualscale_refiner/model.py',REPO/'dualscale_refiner/train_and_eval.py',
           REPO/'reranker/train.py',REPO/'reranker/common.py',REPO/'reranker/build.py',REPO/'reranker/xin.py']
    assert digest(KA)=='9c4b7510b28eb84aa83e7da9685c0f81712ef7dae8bb2b6da9b57b5c3e4adad8'
    plan=dict(split=SIZES,inputs=HASH,kaist=digest(KA),val_G=digest(VAL),code={str(f.relative_to(REPO)):digest(f) for f in files},
       seeds=SEEDS,refiner=ARMS,order=['D1','E1','E2','E3','E4',*list(ARMS)[1:]],detectors=DETS,
       pairing='One refiner and ranker per matching seed. E4 crosses 3 frozen RG detectors with 12 paired seeds.',
       refiner_fit='15 epochs, batch 8 x 2, AdamW lr .0001 wd .001 clip 1, IoU >=.4, earliest best val R1@.7 on archived G',
       features='local even grid fine160 7 columns per second, t=k+min((j+.5)*.16,.98); frozen KAIST text projection',
       E1='A1 scores on original boxes, then replace boxes',E2='frozen A1 rescored with rebuilt features',
       E3='train new 20 epoch A1 on refined pools (in-sample train proposals)',
       E4='3x12 C3 retrained with original RG untouched and refined KAIST. Rebuild all affected features.',
       evaluation='R1@.7, R1@.5, R10@.7, mean IoU, mAP, pool coverage; G raw, rankers stable exact dedup; 5000 recording bootstrap seed 62026',
       comparisons=['D1-D0','E1-A1','E2-A1','E2-E1','E3-E2','E3-A1','E4-C3','E4-E3','E4-D0']+['D1-'+a for a in list(ARMS)[1:]])
    p=OUT/'plan.json'
    if p.exists(): assert read(p)==plan, 'plan drift'
    else: write(p,plan)
    return digest(p)
