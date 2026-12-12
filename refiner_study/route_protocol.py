"""Predeclare all cells before the new development-test run; no labels here."""
from grid_metrics import *
import msvcrt
sys.path.insert(0,str(REPO/'devtest'))
import protocol as legacy, rank as kr, receipts

DEST=PAIR.parent/'route_devtest_v1'
PRIOR=legacy.OUT
PRED=DEST/'predictions'
DSEEDS=[2023,42,17]
CONTROL_MAP={'A0':'A0','A1':'A1','B0':'B0','B1':'B1','C0':'000','C1':'001','C2':'100','C3':'101'}
MAIN=['011','101','111']
EXTRA=['A1-A0','D1-A0','E1-A1','E2-A1','E3-A1','E2-E1','E3-E2','B1-B0','001-A1',
       '011-E3','111-E3','101-A1','011-A0','101-A0','111-A0']
def rowspec():
    old=receipts.receipt('predictions_ready')
    cells={name:dict(key=CONTROL_MAP[r['arm']],d=r['dseed'],s=r['rseed'],old=r['sha256']) for name,r in old.items()}
    assert len(cells)==97
    for s in SEEDS:
        for key in ('D1','E1','E2','E3'):
            cells[f'{key}_s{s}']=dict(key=key,d=None,s=s)
        for d in DSEEDS:
            for key in ('010','011','110','111'):
                cells[f'{key}_d{d}_s{s}']=dict(key=key,d=d,s=s)
    assert len(cells)==289
    return cells

def verify_previous():
    p=read(PRIOR/'COMPLETE.json')
    assert p['inputs']==digest(PRIOR/'predictions_ready.json') and p['n']==1347
    assert digest(PRIOR/'results.json')==p['results'] and digest(REPO/'devtest/score.py')==p['score_code']
    x=read(PRIOR/'design.json')
    assert x['memory']==digest(legacy.MEM) and x['official_sha256']==digest(legacy.OFFICIAL)
    assert digest(legacy.ARCHIVE/'index.jsonl')==x['index']
    assert x['reranker_seeds']==SEEDS and x['detector_seeds']==DSEEDS
    for d,m in receipts.receipt('detectors_ready').items():
        assert digest(PRIOR/'detectors'/f'{d}.json')==m['sha256'] and m['n']==1333
    return x

def predict_path(name,r):
    return ((PRIOR/'predictions') if 'old' in r else PRED)/f'{name}.json'

def spec():
    x=verify_previous()
    v=read(GRID/'plan.json')
    assert v['seeds']==SEEDS and v['detector_seeds']==DSEEDS
    cells=rowspec()
    for name,r in cells.items():
        if 'old' in r: assert digest(predict_path(name,r))==r['old']
    cfg=read(BASE/'plan.json')
    assert all(digest(REPO/k)==v for k,v in cfg['code'].items())
    assert digest(KA)==cfg['kaist']
    return dict(grid_plan=digest(GRID/'plan.json'),original=digest(PRIOR/'COMPLETE.json'),base=digest(BASE/'COMPLETE.json'),
      primary='R1@0.7, all 1347 queries; both previously reported and new controls included, no test-driven selection',
      comparison=MAIN,names=NAMES,contrasts=v['contrasts']+EXTRA,interactions=v['interaction'],
      grid='All 8 cells: gate x refinement x learned reranking. Stable exact dedup, top 10. Raw scores when no reranker.',
      refiners='Use all 12 full dual-scale fits, archived training and validation settings. Refine only source 0/1.',
      pairing='All three fixed detector seeds crossed with all twelve paired refinement/ranking seeds, equal-weight run means.',
      controls='KAIST G unmodified; refine G keeping order; rank original; keep scores then refine; rescore frozen; retrain. Both standalone detectors.',
      selection='earliest validation maximum over 15 refiner or 20 ranking epochs; all previous checkpoints frozen',
      split=dict(all=1347,common=1333,recordings=566,fallback=x['fallback'],rule='All 14 missing-audio queries always use archived G.'),
      stats='Recording-paired 5000 bootstrap replicates, seed 62026. Mean over seeds per query. Short = longest GT <=3 seconds. Exploratory, no multiplicity correction.',
      metrics=['R1@0.7','R1@0.5','R10@0.7','mean IoU','official mAP'],cells=cells,
      code={n:digest(HERE/n) for n in ('route_protocol.py','complete_grid.py','grid_metrics.py','fit.py','joint.py','analyse_refiner.py')})

def enter(stage,gpu=False):
    if not __debug__:raise RuntimeError('requires assertions enabled')
    study.OUT=DEST
    for f in ['logs','tmp','cuda','predictions']:(DEST/f).mkdir(parents=True,exist_ok=True)
    os.environ.update(TMP=str(DEST/'tmp'),TEMP=str(DEST/'tmp'),CUDA_CACHE_PATH=str(DEST/'cuda'))
    h=(DEST/'owner.lock').open('a+b')
    h.seek(0)
    msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
    atexit.register(h.close)
    healthy()
    assert not (DEST/'COMPLETE.json').exists() and not (GRID/'STOP_REQUESTED').exists()
    if gpu:
        LOCK.mkdir()
        path=LOCK/'owner.txt'
        token=f'Task6 route_devtest_v1 {os.getpid()} {stage}'
        path.write_text(token,encoding='utf8')
        def release():
            if path.exists() and path.read_text('utf8')==token:
                path.unlink()
                LOCK.rmdir()
        atexit.register(release)
    def failure(cls,ex,tb):
        event('error',step=stage,reason=repr(ex)[:500])
        sys.__excepthook__(cls,ex,tb)
    sys.excepthook=failure
    event(stage)
    cfg=spec()
    p=DEST/'plan.json'
    if p.exists():assert read(p)==cfg
    else:
        assert stage=='freeze'
        write(p,cfg)
    return cfg

if __name__=='__main__':
    x=enter('freeze')
    event('frozen',plan=digest(DEST/'plan.json'),n=len(x['cells']),new=192)
