"""Score the complete fixed grid. Workers are only created after all predictions pass verification."""
import os,sys,math,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def initialize(repo,gt,qids,masks,short):
    global truth,order,subsets,brief
    sys.path[:0]=[str(repo/'devtest'),str(repo/'upstream/kaist/src'),str(repo/'reranker')]
    truth,order,subsets,brief=gt,qids,masks,short

def evaluate(job):
    from score import calc
    from common import iou
    name,path,sha=job
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    predictions=json.loads(raw)
    hits,metrics=calc(predictions,truth,order,subsets,brief)
    overlaps=[[max(iou(b,w) for w in truth[q]['relevant_windows']) for b in predictions[q]] for q in order]
    best=np.array([r[0] for r in overlaps])
    a=np.column_stack((hits,best>=.5,np.array([max(r) for r in overlaps])>=.7,best))
    assert np.isfinite(a).all() and np.array_equal(hits,best>=.7)
    for key,mask in subsets.items():
        r=metrics[key]
        np.testing.assert_allclose(a[mask].mean(0)*[100,100,100,1],
            [r['r1_07_pct'],r['r1_05_pct'],r['r10_07_pct'],r['mean_iou']],rtol=0,atol=1.e-10)
    return name,metrics,a

def verify(p,cfg):
    ready=p.read(p.DEST/'predictions_ready.json')
    assert ready['plan']==p.digest(p.DEST/'plan.json')
    assert ready['models']==p.digest(p.DEST/'frozen_models.json')
    assert p.models()==p.read(p.DEST/'frozen_models.json')
    assert ready['replay']==p.digest(p.DEST/'validation_replay.json')
    assert ready['features']==p.digest(p.DEST/'audio_hashes.json')
    assert set(ready['hashes'])==set(cfg['cells'])
    official=p.legacy.rows(p.legacy.OFFICIAL)
    fallback=cfg['split']['fallback']
    g=p.read(p.PRIOR/'predictions/A0.json')
    jobs=[]
    for name,r in cfg['cells'].items():
        path=p.predict_path(name,r)
        sha=ready['hashes'][name]
        assert sha==p.digest(path)==r.get('old',sha)
        a=p.read(path)
        assert list(a)==list(official) and all(a[q]==g[q] for q in fallback)
        assert all(1<=len(rows)<=10 and all(len(b)==3 and b[0]<=b[1] and
                   all(map(math.isfinite,b)) for b in rows) for rows in a.values())
        jobs.append((name,path,sha))
        if len(jobs)%50==0:
            p.healthy()
            p.event('verifying',done=len(jobs),total=289)
    assert len(jobs)==289
    p.event('verified',predictions=289,n=len(official),fallback=len(fallback))
    return official,jobs

def aggregate(p,cfg,results,arrays,masks,short,vids):
    groups={k:[name for name,r in cfg['cells'].items() if r['key']==k] for k in p.NAMES}
    cubes={}
    summaries={s:{} for s in masks}
    lookup=cfg['cells']
    for k,group in groups.items():
        ds=p.DSEEDS if k in p.KEYS+['B0','B1'] else [None]
        seeds=[None] if k in ['000','100','A0','B0','B1'] else p.SEEDS
        by_pair={(lookup[name]['d'],lookup[name]['s']):name for name in group}
        names=[by_pair[d,s] for d in ds for s in seeds]
        assert len(names)==len(set(names))==len(group)
        a=np.stack([arrays[n] for n in names]).reshape(len(ds),len(seeds),len(vids),4)
        cubes[k]=a
        for split,mask in masks.items():
            rows=[results[n][split] for n in names]
            vs=[dict(first=r['first'],r1_07=r['r1_07_pct'],r1_05=r['r1_05_pct'],r10_07=r['r10_07_pct'],
                     mAP=r['map_pct'],mean_iou=r['mean_iou'],short_r1_07=r['short_r1_07_pct'],
                     short_mean_iou=r['short_mean_iou']) for r in rows]
            avg=p.summary(vs)
            avg['r1_by_detector']=(100*a[:,:,mask,0].mean((1,2))).tolist()
            summaries[split][k]=avg
    assert sum(v['n'] for v in summaries['full'].values())==289
    effects={}
    sizes={}
    for split,mask in masks.items():
        for suffix,use in [('',mask),('_short',mask&short)]:
            p.healthy()
            key=split+suffix
            p.event('pairing',split=key,n=int(use.sum()))
            sizes[key]=dict(n=int(use.sum()),recordings=len(set(vids[use])))
            effects[key]=p.compare(cubes,vids,use,cfg['contrasts'])
            # AP is already an average over queries. Report paired run means only.
            if not suffix:
                for pair in cfg['contrasts']:
                    a,b=pair.split('-')
                    effects[key][pair]['mAP_pp']=summaries[split][a]['mAP']-summaries[split][b]['mAP']
    return summaries,cubes,effects,sizes

def report(p,cfg,output):
    md=['# Task 6 三套方案与全部开发测试对照','',
        '各方案包含相同的 KAIST 候选和一个额外重叠窗检测器。输入门控只作用于额外检测器。精修只作用于 KAIST 候选。关闭学习式重排时直接按原始分数合并。独立对照另列。','',
        '全量 1,347 条查询，566 段录音。缺音频的 14 条统一采用原始 KAIST 结果。短事件指最长标注不超过 3 秒。首选与前十以 IoU 至少为 0.7 统计，平均 IoU 使用 0 到 1，其余指标均为百分数。','']
    for split,title in [('full','全量开发测试'),('common','有音频的共同子集')]:
        m=output['summary'][split]
        e=output['effects'][split]
        es=output['effects'][split+'_short']
        short_n=output['sizes'][split+'_short']['n']
        n=output['sizes'][split]['n']
        md+=['## '+title+f'（{n} 条，其中短事件 {short_n} 条）','']+p.report_rows(m,m,p.KEYS)
        md+=['','### KAIST 与单独检测器对照','']+p.report_rows(m,m,['A0','D1','A1','E1','E2','E3','B0','B1'])
        md+=['','### 所有预定配对比较','']+p.report_changes(e,cfg['contrasts'])
        md+=['','### 短事件','']+p.report_changes(es,['D1-A0','011-001','101-001','111-101','111-011','011-101'])
        md+=['','### 交互作用','',
             '|比较|首选变化（百分点）|95% 区间|','|---|---:|---:|']
        for key,name in [('110-100-010+000','没有重排时，门控带来的精修增益变化'),
                         ('111-101-011+001','有重排时，门控带来的精修增益变化'),
                         ('gate+refine+ranking_interaction','上述交互作用之差（有重排减无重排）')]:
            r=e[key]['first']
            lo,hi=r['ci95']
            md.append(f"|{name}|{r['pp']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|")
        md.append('')
    md+=['## 解释范围','',
         '组合使用 3 个检测器种子与 12 个匹配的精修或重排种子，按单次运行等权取平均。胜平负按配对运行的首选命中数统计，多个运行共享权重和查询。原始 KAIST 排序保留重复项。合并和学习式排序对相同区间去重，取前十。','',
         '差值使用未舍入的命中数。先按查询平均配对种子差异，再按录音重抽样 5,000 次。95% 区间以固定权重为条件。短事件及多项比较为探索性结果，未做多重比较校正。','',
         '全部预测通过核验后统一评分。97 份历史预测已在此前报告过，本轮复核原分数并补充 192 份新预测。三套方案预先确定，未用开发测试选择权重或调整模型。']
    (p.DEST/'results.md').write_text('\n'.join(md)+'\n',encoding='utf8')

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import route_infer as p
    cfg=p.enter('score_start')
    official,jobs=verify(p,cfg)
    gtfile=p.legacy.DATA/'manifests/official_35fcbaf/castella_test_release.jsonl'
    label_sha=p.digest(gtfile)
    assert label_sha==p.read(p.PRIOR/'COMPLETE.json')['labels']
    gt=p.legacy.rows(gtfile)
    assert set(gt)==set(official) and all(gt[q]['vid']==official[q]['vid'] for q in gt)
    qs=list(official)
    vids=np.array([official[q]['vid'] for q in qs])
    short=np.array([max(b-a for a,b in gt[q]['relevant_windows'])<=3 for q in qs])
    masks={'full':np.ones(len(qs),bool),'common':np.array([q not in cfg['split']['fallback'] for q in qs])}
    assert len(qs)==1347 and len(set(vids))==566 and masks['common'].sum()==1333
    old=p.read(p.PRIOR/'results.json')['per_run']
    assert set(old)=={k for k,v in cfg['cells'].items() if 'old' in v}
    results,arrays={},{}
    with ProcessPoolExecutor(max_workers=4,initializer=initialize,initargs=(p.REPO,gt,qs,masks,short)) as pool:
        for name,metrics,values in pool.map(evaluate,jobs):
            p.healthy()
            if name in old: assert old[name]==metrics,name
            results[name]=metrics
            arrays[name]=values
            if len(results)%10==0 or len(results) in (97,289):
                p.event('scoring',done=len(results),total=289)
    assert set(results)==set(cfg['cells'])
    s,c,e,n=aggregate(p,cfg,results,arrays,masks,short,vids)
    output=dict(plan=p.digest(p.DEST/'plan.json'),names=p.NAMES,sizes=n,summary=s,effects=e,per_run=results,
                primary=cfg['primary'],stats=cfg['stats'],reproduced=len(old))
    p.write(p.DEST/'results.json',output)
    np.savez_compressed(p.DEST/'per_query.npz',qids=qs,vids=vids,short=short,common=masks['common'],**c)
    report(p,cfg,output)
    p.write(p.DEST/'COMPLETE.json',dict(plan=output['plan'],inputs=p.digest(p.DEST/'predictions_ready.json'),
          score_code=p.digest(__file__),labels=label_sha,results=p.digest(p.DEST/'results.json'),
          per_query=p.digest(p.DEST/'per_query.npz'),report=p.digest(p.DEST/'results.md'),
          predictions=289,added=192,reproduced=len(old),n=len(qs)))
    p.event('complete',predictions=289,reproduced=97,queries=len(qs))

if __name__=='__main__': main()
