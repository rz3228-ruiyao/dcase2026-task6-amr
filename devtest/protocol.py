"""Immutable Task 6 devtest C design. All products go under the paired run, outside Git."""
from pathlib import Path
import datetime, hashlib, json, os, shutil, sys, time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO.parent
PAIR = ROOT / 'task6_seedcheck/paired_v2'
SRC = ROOT / 'experiments/dcase2026_task6'
DATA = Path(os.environ.get('DCASE_ROOT', 'D:/DCASE2026_Task6'))
OLD = DATA / 'runs/rerank_v2'
TRAIN = PAIR / 'runs/rerank_v2'
OUT = PAIR / 'devtest_C'
LOCK = ROOT / 'experiments/dcase2025_task1/shared/GPU_BUSY'
AUDIO = DATA / 'assets/castella'
OVER = AUDIO / 'm2d2025_f32_v1_full1347'
OFFICIAL = SRC / '报告/04_IoU质量重排/显著性提案融合/test_predictions.jsonl'
ARCHIVE = DATA / 'runs/single_session/Q1_devtest_frozen_2023/native'
MEM = OLD / 'inputs/memory_w2.0_test.pt'
DSEEDS = [2023,42,17]
RSEEDS = [2023,42,17,7,99,123,11,13,19,29,31,37]
PLAN_HASH = '9591f045cccc769ff3607bef22491dec5757dae28b8fca753af039125a176bc1'
DET = {n+('' if d==2023 else f's{d}'): (g,d) for n,g in [('RM2023','R'),('F160g','RG')] for d in DSEEDS}

def detector(name):
    return (TRAIN if DET[name][0]=='RG' else OLD)/'xfit'/name

def read(path):
    return json.loads(path.read_text('utf-8-sig'))

def rows(path):
    a = [json.loads(l) for l in path.read_text('utf-8-sig').splitlines() if l.strip()]
    res = {t['qid']: t for t in a}
    assert len(a)==len(res), path
    return res

def digest(f):
    h = hashlib.sha256()
    with f.open('rb') as z:
        for block in iter(lambda:z.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n','utf8')
    for trial in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if trial==5: raise
            time.sleep(.2)

def status(stage, **values):
    obj=dict(time=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
             pid=os.getpid(),stage=stage,**values)
    write(OUT/'status.json',obj)
    line=json.dumps(obj,ensure_ascii=False,allow_nan=False)
    with (OUT/'events.jsonl').open('a',encoding='utf8') as fp:
        fp.write(line+'\n')
    print(line,flush=True)

def healthy():
    if any((f/'STOP_REQUESTED').exists() for f in (OUT,PAIR,TRAIN,TRAIN/'xfit',OLD,OLD/'xfit')):
        raise RuntimeError('STOP_REQUESTED')
    if shutil.disk_usage(PAIR).free<5*2**30: raise RuntimeError('Low output disk space')

def design():
    assert digest(PAIR/'frozen_plan.json')==PLAN_HASH
    jobs=[j for j in read(PAIR/'frozen_plan.json')['runs'] if j['group'] in ('base','R','RG')]
    assert len(jobs)==len({j['run'] for j in jobs})==84
    assert {(j['detector'],j['reranker_seed']) for j in jobs}=={(d,r) for d in [None,*DET] for r in RSEEDS}
    a=rows(OFFICIAL)
    overlay=read(DATA/'runs/full_version/full_test/overlay.json')
    miss=[q for q,r in a.items() if r['vid'] in overlay['absent']]
    assert len(a)==1347 and len(miss)==14 and len({r['vid'] for r in a.values()})==566
    assert set(rows(ARCHIVE/'index.jsonl'))==set(a)
    meta=read(OLD/'inputs/memory_w2.0_manifest.json')['splits']['test']
    assert digest(MEM)==meta['sha256'] and digest(ARCHIVE/'index.jsonl')==meta['archive_index']
    dets={}
    for name,(g,d) in DET.items():
        f=detector(name)
        audit=read(PAIR/f'audit_{name}.json')
        cfg=read(f/'config.json')
        cal=read(f/'calibration_200.json')
        assert cfg['run_key']==audit['run_key'] and audit['epoch']==200
        assert cfg['exp']=='G2R' and d==cfg['seed']==audit['cpu']==audit['cuda']==audit['seed']
        assert audit['gate']==(g=='RG') and cal['model_sha256']==digest(f/'best.pth')
        dets[name]=dict(seed=d,arm=g,epoch=cal['best_epoch'],sha256=cal['model_sha256'])
    rr={}
    train_hash=digest(REPO/'reranker/train.py')
    for j in jobs:
        f=TRAIN/'runs'/j['run']
        cfg=read(f/'config.json')
        s=read(f/'summary.json')
        assert cfg['seed']==j['reranker_seed'] and cfg['inputs']==j['prefix']
        assert cfg['pointwise'] and not any(cfg[k] for k in ('no_text','no_set','final','no_p','score_only'))
        assert cfg['code_sha256']==train_hash and s['weights_sha256']==digest(f/'best.pth')
        rr[j['run']]=dict(seed=cfg['seed'],prefix=j['prefix'],det=j['detector'],arm=j['group'],
                          epoch=s['best_epoch'],sha256=s['weights_sha256'])
    return dict(system='C3',split='CASTELLA devtest',primary='R1@0.7',detectors=dets,models=rr,
        plan_sha256=PLAN_HASH,official_sha256=digest(OFFICIAL),memory=meta['sha256'],index=meta['archive_index'],
        n=1347,complete=1333,fallback=miss,detector_seeds=DSEEDS,reranker_seeds=RSEEDS,
        rules=['A0 released G as archived','A1 original pool + RR','B0 R alone','B1 RG alone',
               'C0 original + R raw','C1 original + R RR','C2 original + RG raw','C3 original + RG RR'],
        protocol='All arms use G on the same 14 missing queries. Stable score order then exact dedup top 10 for A1/C. B native. Query-level seed averages before recording bootstrap, fixed paired seeds. Short: longest GT <=3s. Full and common-audio subsets. 5000 draws seed 62026.',
        contrasts=['A1-A0','B1-B0','C1-C0','C2-C0','C3-C1','C3-C2','C3-C0','C3-C2-C1+C0','C3-A0','C3-A1','C1-A1'])

def enter(stage, gpu=True):
    import msvcrt, atexit
    if not __debug__: raise RuntimeError('Requires assertions enabled')
    healthy()
    OUT.mkdir(exist_ok=True)
    handle=(OUT/'owner.lock').open('a+b')
    handle.seek(0)
    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    atexit.register(handle.close)
    if gpu:
        LOCK.mkdir()
        owner=LOCK/'owner.txt'
        token=f'task6 devtest C {os.getpid()} {stage}'
        owner.write_text(token,encoding='utf8')
        def release():
            if owner.is_file() and owner.read_text('utf8')==token:
                owner.unlink()
                LOCK.rmdir()
        atexit.register(release)
    path=OUT/'design.json'
    if (OUT/'COMPLETE.json').exists(): raise RuntimeError('Already complete')
    for d in ['temp','jit','cuda','numba']:
        (OUT/d).mkdir(exist_ok=True)
    os.environ.update(TRITON_CACHE_DIR=str(PAIR/'triton'),CUDA_CACHE_PATH=str(OUT/'cuda'),
        NUMBA_CACHE_DIR=str(OUT/'numba'),TMP=str(OUT/'temp'),TEMP=str(OUT/'temp'),
        DCASE_ROOT=str(DATA),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
    old_hook=sys.excepthook
    def fail(cls,ex,tb):
        status('ERROR',step=stage,reason=repr(ex)[:600])
        old_hook(cls,ex,tb)
    sys.excepthook=fail
    status(stage)
    obj=design()
    if path.exists():
        assert read(path)==obj, 'Frozen inputs or model changed'
    else:
        assert stage=='features'
        write(path,obj)
    return obj
