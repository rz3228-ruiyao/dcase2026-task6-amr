"""Complete the missing ungated + refined cell on the existing development cohort."""
import study
from study import *
import joint,torch
from contextlib import contextmanager
import subprocess,traceback
BASE=OUT
GRID=PAIR.parent/'route_grid_v1'
PLAIN=['RM2023','RM2023s42','RM2023s17']
PAIRS=list(zip(PLAIN,DETS))
def plan_grid():
    old=read(BASE/'COMPLETE.json')
    assert old['results']==digest(BASE/'results.json') and old['plan']==digest(BASE/'plan.json')
    spec=read(BASE/'plan.json')
    assert spec['seeds']==SEEDS and spec['detectors']==DETS
    assert all(digest(REPO/k)==v for k,v in spec['code'].items())
    assert all(digest(HERE/f)==old['code'][f] for f in ('joint.py','analyse_refiner.py'))
    assert all(digest(BASE/k)==v for k,v in old['receipts'].items())
    for f in ('train','val'):
        assert (OLD/'inputs'/f'KA_A_base_{f}.pt').is_file()
    inputs={}
    for ds in PAIRS:
        for d in ds:
            for sp in SIZES:
                path=OLD/'inputs'/f'KA_{d}_{sp}.json'
                cfg=read(path)
                assert cfg['count']==SIZES[sp] and cfg['detector']==d and cfg['base_sha256']==joint.RELEASE[sp][0]
                inputs[path.stem]=cfg['sha256']
    rule=dict(split=SIZES,seed_pairs=PAIRS,detector_seeds=[2023,42,17],seeds=SEEDS,
       old_plan=old['plan'],old_results=old['results'],inputs=inputs,training=digest(__file__),
       train_job='Ungated overlapping detector + D1-refined KAIST pool + retrained ranker. Match the E4 protocol.',
       primary='R1@0.7. Earliest best validation epoch. Query averages over paired seeds then 5000 recording resamples, seed 62026.',
       grid='Fixed KAIST + additional detector. Axes in order: gate, refinement, reranker. Raw uses original scores; all stable exact dedup.',
       contrasts=['010-000','100-000','110-100','110-010','001-000','011-010','101-100','111-110',
                  '011-001','101-001','111-101','111-011','011-101','111-001','110-000','010-100'],
       interaction='gate by refiner at each ranking setting, and difference of interactions')
    p=GRID/'plan.json'
    if p.exists(): assert read(p)==rule
    else: write(p,rule)
    return digest(p)
@contextmanager
def output_scope():
    before=joint.OUT,joint.RR
    try:
        joint.OUT,joint.RR=GRID,GRID/'joint'
        yield
    finally: joint.OUT,joint.RR=before
def run():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    event('preflight')
    plan=plan_grid()
    base={sp:load(sp) for sp in SIZES}
    updated={sp:joint.rebuild(sp,base[sp],{s:joint.refine_boxes('D1',s,sp) for s in SEEDS},True) for sp in SIZES}
    # Check identical input preparation against all 12 previously fitted gated rankers.
    replay={sp:load(sp,'KA_'+DETS[0]) for sp in SIZES}
    for seed in SEEDS:
        r=read(BASE/'joint/runs'/f'E4_{DETS[0]}_s{seed}'/'receipt.json')
        for sp in SIZES:
            data=joint.join_rg(updated[sp][seed],base[sp],replay[sp])
            assert r['input'][sp]==joint.input_hash(data)
    del replay,data
    event('replay_ok',cells=12)
    hashes={}
    for d in PLAIN:
        rg={sp:load(sp,'KA_'+d) for sp in SIZES}
        with output_scope():
            for s in SEEDS:
                healthy()
                name=f'refined_{d}_s{s}'
                inputs={sp:joint.join_rg(updated[sp][s],base[sp],rg[sp]) for sp in SIZES}
                hashes[name]=joint.seal(name,inputs['val'],joint.retrain(name,s,inputs))
                event('progress',completed=len(hashes),total=36,detector=d,seed=s)
    assert len(hashes)==36
    write(GRID/'trained.json',dict(plan=plan,scores=hashes))
    event('training_complete',count=len(hashes))
    while not (GRID/'analysis_ready.json').exists():
        healthy()
        time.sleep(5)
    script=HERE/'grid_metrics.py'
    assert read(GRID/'analysis_ready.json')==dict(plan=plan,code=digest(script))
    subprocess.run([sys.executable,'-B','-X','utf8','-u',str(script)],check=True,
                   env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    assert read(GRID/'COMPLETE.json')['results']==digest(GRID/'results.json')
    event('complete',count=36)
def acquire_grid():
    import msvcrt
    assert __debug__
    for n in ['tmp','cuda','logs']: (GRID/n).mkdir(parents=True,exist_ok=True)
    handle=(GRID/'owner.lock').open('a+b')
    handle.seek(0)
    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    atexit.register(handle.close)
    healthy()
    if (GRID/'COMPLETE.json').exists() or (BASE/'STOP_REQUESTED').exists(): raise RuntimeError('complete or paused')
    LOCK.mkdir()
    token=f'Task6 route_grid_v1 {os.getpid()}'
    f=LOCK/'owner.txt'
    f.write_text(token,encoding='utf8')
    def release():
        if f.is_file() and f.read_text('utf8')==token:
            f.unlink()
            LOCK.rmdir()
    atexit.register(release)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    study.OUT=GRID
    os.environ.update(CUDA_CACHE_PATH=str(GRID/'cuda'),TMP=str(GRID/'tmp'),TEMP=str(GRID/'tmp'))
    acquire_grid()
    try:
        run()
    except BaseException as e:
        event('error',reason=repr(e)[:500])
        traceback.print_exc()
        raise
