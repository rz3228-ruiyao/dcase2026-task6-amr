"""Recompute validation metrics from recorded predictions. No inference in this file."""
from joint import *
from standalone_eval.eval import compute_mr_ap

def top(boxes,scores):
    seen=set()
    for i in sorted(range(len(scores)),key=lambda j:-scores[j]):
        b=tuple(boxes[i])
        if b in seen: continue
        seen.add(b)
        yield [*b,float(scores[i])]
        if len(seen)==10: break

def metrics(val,boxes,order,scores=None):
    pred=[]
    counts=np.zeros((2,3))
    raw=[]
    for i,(x,bs) in enumerate(zip(val,boxes)):
        if scores is None:
            p=[[*bs[j],float(s)] for j,s in order[i]]
        else:
            assert len(scores[i])==len(bs)
            p=list(top(bs,scores[i]))
        assert 1<=len(p)<=10
        pred.append(dict(qid=x['qid'],pred_relevant_windows=p))
        wins=x['windows']
        hf=max(iou(p[0],w) for w in wins)
        raw.append([int(hf>=.7),int(hf>=.5),int(any(hit(b,wins) for b in p)),hf,int(any(hit(b,wins) for b in bs))])
        for w in wins:
            counts[int(w[1]-w[0]>5)]+=[1,hit(p[0],[w]),any(hit(b,[w]) for b in p)]
    gt=[dict(qid=x['qid'],relevant_windows=x['windows']) for x in val]
    ap=float(compute_mr_ap(pred,gt,num_workers=1)['average'])
    a=np.array(raw)
    assert np.isfinite(a).all() and len(a)==341
    short=np.array([max(e-s for s,e in x['windows'])<=3 for x in val])
    assert short.sum()==66
    out=dict(first=int(a[:,0].sum()),r1_07=100*a[:,0].mean(),r1_05=100*a[:,1].mean(),
             r10_07=100*a[:,2].mean(),mean_iou=a[:,3].mean(),coverage=100*a[:,4].mean(),mAP=ap,
             short_r1_07=100*a[short,0].mean())
    for (n,h1,h10),key in zip(counts,('event_le5','event_gt5')):
        out[key+'_n']=int(n)
        out[key+'_first']=100*h1/n
        out[key+'_top10']=100*h10/n
    return a,out

def boot(delta,vids,mask):
    x=delta.mean(axis=(0,1))[mask]
    _,idx=np.unique(vids[mask],return_inverse=True)
    count=np.bincount(idx)
    means=np.bincount(idx,weights=x)
    draws=np.random.default_rng(62026).integers(0,len(count),(5000,len(count)))
    samples=100*means[draws].sum(1)/count[draws].sum(1)
    per=100*delta[:,:,mask].mean(-1)
    return dict(pp=float(100*x.mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                mean_gains=float((delta[:,:,mask]>0).sum(-1).mean()),mean_losses=float((delta[:,:,mask]<0).sum(-1).mean()),
                by_detector_pp=per.mean(1).tolist(),paired_seed_pp=per.tolist())

def summary(records):
    avg={k:float(np.mean([r[k] for r in records])) for k in records[0] if k not in ('seed','detector')}
    avg['n']=len(records)
    avg['sd_r1']=float(np.std([r['r1_07'] for r in records],ddof=1)) if len(records)>1 else None
    return avg

def report(full):
    plan=read(OUT/'plan.json')
    seal=read(RR/'sealed.json')
    assert seal['plan']==digest(OUT/'plan.json')
    val=load('val')
    vids=np.array([x['vid'] for x in val])
    short=np.array([max(e-s for s,e in x['windows'])<=3 for x in val])
    order=g_order(val)
    rg={d:load('val','KA_'+d) for d in DETS}
    original=[x['boxes'] for x in val]
    def refined(arm,s):
        d=refine_boxes(arm,s,'val')
        return [d[x['qid']] for x in val]
    def saved(key):
        p=RR/'scores'/f'{key}.json'
        assert digest(p)==seal['scores'][key]
        t=read(p)
        assert t['qids']==[x['qid'] for x in val]
        return t['scores']
    groups=['D0','D1','A1','E1','E2','E3','C3','E4']
    if full:groups+=list(ARMS)[1:]
    cubes,means,per={},{},{}
    for arm in groups:
        healthy()
        event('analysis',arm=arm,full=full)
        cells=[]
        recs=[]
        for d in (DETS if arm in ('C3','E4') else [None]):
            block=[]
            for s in (SEEDS if arm!='D0' else [None]):
                scores=None
                if arm=='D0':
                    boxes=original
                elif arm.startswith('D'):
                    boxes=refined(arm,s)
                elif arm=='A1':
                    boxes=original
                    scores=checked_scores(OLD/'runs'/f'KA_A_base_s{s}',val)
                elif arm=='C3':
                    boxes=[x['boxes'] for x in rg[d]]
                    scores=checked_scores(OLD/'runs'/f'KA_{d}_s{s}',rg[d])
                else:
                    boxes=refined('D1',s)
                    if d: boxes=[bs+x['boxes'][-10:] for bs,x in zip(boxes,rg[d])]
                    key=(arm+'_'+d if d else arm)+f'_s{s}'
                    scores=saved(key)
                a,m=metrics(val,boxes,order,scores)
                if arm.startswith('D') and s is not None:
                    assert m['first']==read(OUT/'models'/f'{arm}_s{s}'/'done.json')['first']
                block.append(a)
                recs.append(dict(seed=s,detector=d,**m))
            cells.append(block)
        cubes[arm]=np.array(cells)
        per[arm],means[arm]=recs,summary(recs)
    assert means['D0']['first']==118 and round(means['A1']['r1_07'],2)==47.17
    assert round(means['C3']['r1_07'],2)==48.22
    effects={}
    for key in plan['comparisons']:
        a,b=key.split('-')
        if a not in cubes or b not in cubes: continue
        diff=cubes[a]-cubes[b]
        first=diff[:,:,:,0]
        effects[key]=dict(main=boot(first,vids,np.ones(len(val),dtype=bool)),
                          short=boot(first,vids,short),
                          top10=boot(diff[:,:,:,2],vids,np.ones(len(val),dtype=bool)),
                          coverage=boot(diff[:,:,:,4],vids,np.ones(len(val),dtype=bool)))
    dest='results' if full else 'joint_results'
    write(OUT/(dest+'.json'),dict(plan=seal['plan'],split='validation',n=len(val),recordings=len(set(vids)),
          short=int(short.sum()),summary=means,contrasts=effects,per_run=per))
    np.savez_compressed(OUT/(dest+'_per_query.npz'),qids=[x['qid'] for x in val],vids=vids,short=short,
        metrics=['first07','first05','top10','iou','coverage'],**cubes)
    md=['# Task 6 边界精修验证实验','',
        '训练集 2,069 条查询，验证集 341 条查询，来自 172 段验证录音。按验证集首位命中数选择最早达到最高值的轮次。下表为逐次运行的均值，不做模型集成。','',
        '|系统|次数|R1@0.7 (%)|R1@0.5 (%)|R10@0.7 (%)|mAP (%)|全池覆盖率 (%)|平均 IoU|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,m in means.items():
        md.append(f"|{a}|{m['n']}|{m['r1_07']:.2f}|{m['r1_05']:.2f}|{m['r10_07']:.2f}|{m['mAP']:.2f}|{m['coverage']:.2f}|{m['mean_iou']:.4f}|")
    md+=['','D0 沿用原始 G 顺序。D1 仅精修 KAIST 边界。A1 是原始候选的学习式重排。E1 保留 A1 的分数，E2 重算特征后用冻结 A1 打分，E3 重训重排器。C3 在 A1 基础上加入门控检测器的候选并重训。E4 在 C3 中只精修 KAIST 区间，再重训重排器。D 组保留 G 的重复项，学习排序组按分数降序对完全相同的区间去重。','',
         'E3 和 E4 的训练候选由同一精修器在其训练集上生成。精修器与重排器按相同种子配对，C3 与 E4 再交叉三个已冻结的检测器种子。']
    if full:
        md+=['','D2 只保留 0.5 秒半窗，D3 只保留 1.2 秒半窗，D4 屏蔽两路显式差值，D5 屏蔽文本注意力输出，D6 把 1 Hz 特征复制到相同时间位置，D7 移除交叉熵，D8 仅保留交叉熵。']
    md+=['','|R1@0.7 比较|差值（百分点）|95% 区间|平均新增命中|平均丢失命中|',
         '|---|---:|---:|---:|---:|']
    for k,v in effects.items():
        m=v['main']
        lo,hi=m['ci95']
        md.append(f"|{k}|{m['pp']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{m['mean_gains']:.2f}|{m['mean_losses']:.2f}|")
    md+=['','按查询先取配对种子的平均差，再按录音抽样 5,000 次，随机种子为 62026。区间以已选权重为条件，未做多重比较校正。最长标注不超过 3 秒的 66 条查询另作探索性分析，详见 JSON。按 5 秒分组的结果以标注区间为单位。']
    (OUT/(dest+'.md')).write_text('\n'.join(md)+'\n',encoding='utf8')
