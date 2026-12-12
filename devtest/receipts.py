"""Bind each stage to the frozen design, dependencies and previous receipts."""
from protocol import HERE, OUT, PAIR, REPO, SRC, DET, TRAIN, digest, read, write

DESIGN_SHA = 'ca271823572472044b9487a27c206860b616a82cffd113b7669302e65a18f5f0'
FEATURE_SHA = '92e9608b2a1c3e3763b2f604e8c4b7efb8a06cf9db91374721a954b1de9d3317'
PARENTS = {'detector_check': (), 'rank_check': ('detector_check',),
           'detectors_ready': ('rank_check',), 'predictions_ready': ('detectors_ready',)}

def fingerprint():
    assert digest(OUT/'design.json') == DESIGN_SHA
    assert digest(OUT/'features.json') == FEATURE_SHA
    files = [HERE/f for f in ('protocol.py','receipts.py','predict_detector.py','rank.py')]
    files += [REPO/'reranker'/f for f in ('train.py','xin.py','frozen_kaist.py','common.py','build.py')]
    files += [PAIR/'fine160_branch.py', SRC/'完全版'/'cache_v.py', SRC/'runner'/'controlled.py']
    files += [TRAIN/'xfit'/f'{n}.fine160.json' for n in DET if DET[n][0]=='RG']
    return dict(plan=DESIGN_SHA, features=FEATURE_SHA, code={p.name:digest(p) for p in files})

def receipt(stage):
    path = OUT/f'{stage}.json'
    doc = read(path)
    assert doc['stage']==stage and doc['fingerprint']==fingerprint(), stage
    assert doc['parents']==parents(stage), stage
    return doc['result']

def parents(stage):
    hashes = {}
    for previous in PARENTS[stage]:
        receipt(previous)
        hashes[previous] = digest(OUT/f'{previous}.json')
    return hashes

def begin(stage):
    fingerprint()
    parents(stage)
    assert not (OUT/f'{stage}.json').exists(), 'Already sealed: '+stage

def seal(stage, result):
    begin(stage)
    write(OUT/f'{stage}.json', dict(stage=stage, fingerprint=fingerprint(),
                                    parents=parents(stage), result=result))

def cells(plan):
    result = {'A0': ('A0', None, None)}
    for name, (branch,d) in DET.items():
        for arm in (('B0','C0') if branch=='R' else ('B1','C2')):
            result[f'{arm}_{name}'] = (arm,d,None)
    for run,j in plan['models'].items():
        arm = {'base':'A1','R':'C1','RG':'C3'}[j['arm']]
        d = DET[j['det']][1] if j['det'] else None
        assert j['det'] is None or DET[j['det']][0]==j['arm']
        result[run] = (arm,d,j['seed'])
    assert len(result)==len(set(result.values()))==97
    return result
