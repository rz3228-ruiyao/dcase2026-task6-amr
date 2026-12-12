"""Validation and paired comparison utilities for the three-component study."""
from complete_grid import *
from analyse_refiner import metrics,summary,boot
import numpy as np
from common import hit

NAMES={'000':'原分数合并','010':'仅边界精修','100':'仅输入门控','110':'输入门控＋精修',
       '001':'仅重排','011':'重排＋精修','101':'重排＋输入门控','111':'重排＋输入门控＋精修',
       'A0':'原始 KAIST','A1':'KAIST 候选重排','B0':'单独额外检测器','B1':'单独额外检测器＋门控',
       'D1':'KAIST 精修，原始排序','E1':'KAIST 保留重排分数后精修',
       'E2':'KAIST 精修后用原重排器评分','E3':'KAIST 精修后重训重排器'}
KEYS=['000','010','100','110','001','011','101','111']
def trained():
    obj=read(GRID/'trained.json')
    assert digest(GRID/'plan.json')==obj['plan'] and len(obj['scores'])==36
    for d in PLAIN:
        for s in SEEDS:
            name=f'refined_{d}_s{s}'
            f=GRID/'joint/runs'/name
            r=read(f/'receipt.json')
            assert r['seed']==s and r['plan']==obj['plan']
            assert digest(f/'best.pth')==r['weights'] and digest(f/'val_scores.json')==r['scores']
            assert digest(GRID/'joint/scores'/f'{name}.json')==obj['scores'][name]
    return obj

def compare(cubes,vids,mask,keys):
    result={}
    def delta(key,values):
        diffs={}
        for i,desc in enumerate(['first','loose','top10','miou','coverage'][:values.shape[-1]]):
            d=values[...,i]
            m=boot(d,vids,mask)
            z=d[:,:,mask].sum(axis=-1)
            m['wins_ties_losses']=[int((z>0).sum()),int((z==0).sum()),int((z<0).sum())]
            if '+' in key or i==3:
                for k in ('mean_gains','mean_losses'):m.pop(k)
            diffs[desc]=m
        result[key]=diffs
    for key in keys:
        a,b=key.split('-')
        delta(key,cubes[a]-cubes[b])
    diff=[]
    for r in '01':
        z=cubes['11'+r]-cubes['10'+r]-cubes['01'+r]+cubes['00'+r]
        delta(f'11{r}-10{r}-01{r}+00{r}',z)
        diff.append(z)
    delta('gate+refine+ranking_interaction',diff[1]-diff[0])
    return result

def report_rows(m,mm,select):
    md=['|方法|次数|首选命中率|前十命中率|mAP|首选命中率（IoU 0.5）|平均 IoU|短事件首选命中率|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in select:
        v=m[k]
        md.append(f"|{NAMES[k]}|{v['n']}|{v['r1_07']:.2f}|{v['r10_07']:.2f}|{v['mAP']:.2f}|{v['r1_05']:.2f}|{v['mean_iou']:.4f}|{mm[k]['short_r1_07']:.2f}|")
    return md
def report_changes(ef,keys):
    md=['|比较（前者减后者）|首选变化（百分点）|95% 区间|胜 / 平 / 负|',
        '|---|---:|---:|---:|']
    for key in keys:
        x=ef[key]['first']
        lo,hi=x['ci95']
        a,b=key.split('-')
        md.append(f"|{NAMES[a]} 减 {NAMES[b]}|{x['pp']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{' / '.join(map(str,x['wins_ties_losses']))}|")
    return md
def validation():
    assert not (GRID/'COMPLETE.json').exists()
    study.OUT=GRID
    torch.set_num_threads(1)
    trained()
    plan=read(GRID/'plan.json')
    items=load('val')
    qids=[x['qid'] for x in items]
    vids=np.array([x['vid'] for x in items])
    short=np.array([max(e-b for b,e in x['windows'])<=3 for x in items])
    assert short.sum()==66 and len(set(vids))==172
    val_sets={d:load('val','KA_'+d) for pair in PAIRS for d in pair}
    for d,v in val_sets.items():
        assert all(x['qid']==y['qid'] and x['boxes']==y['boxes'][:-10] and y['source'][-10:].tolist()==[2]*10 for x,y in zip(items,v))
    refined={s:joint.refine_boxes('D1',s,'val') for s in SEEDS}
    old=read(BASE/'results.json')
    assert digest(BASE/'results.json')==plan['old_results']
    controls=read(PAIR/'paired.json')
    per,means,cubes={},{},{}
    for key in KEYS:
        event('grid_analysis',arm=key,name=NAMES[key])
        gate,fix,learn=map(int,key)
        block,records=[],[]
        for idx,pair in enumerate(PAIRS):
            d=pair[gate]
            v=val_sets[d]
            a=[]
            for s in (SEEDS if fix or learn else [None]):
                boxes=[(refined[s][x['qid']]+x['boxes'][-10:] if fix else x['boxes']) for x in v]
                if not learn:
                    scores=[x['score'].tolist() for x in v]
                else:
                    if not fix: folder=OLD/'runs'/f'KA_{d}_s{s}'
                    elif gate: folder=BASE/'joint/runs'/f'E4_{d}_s{s}'
                    else: folder=GRID/'joint/runs'/f'refined_{d}_s{s}'
                    scores=joint.checked_scores(folder,[dict(x,boxes=b) for x,b in zip(v,boxes)])
                z,m=metrics(items,boxes,None,scores)
                if not fix:
                    stored=controls['details']['RG' if gate else 'R'][str(plan['detector_seeds'][idx])]['rr' if learn else 'raw']
                    assert m['first']==stored['per'][SEEDS.index(s) if learn else 0]
                if key in ('101','111'):
                    prev=old['per_run']['C3' if key=='101' else 'E4'][idx*12+SEEDS.index(s)]
                    assert m['first']==prev['first'] and m['mAP']==prev['mAP']
                a.append(z)
                records.append(dict(seed=s,detector=d,**m))
            block.append(a)
        cubes[key]=np.array(block)
        means[key]=summary(records)
        per[key]=records
    assert sum(v['n'] for v in means.values())==222
    assert abs(means['001']['r1_07']-48.47670250896057)<1e-6
    effects={k:compare(cubes,vids,m,plan['contrasts']) for k,m in [('all',np.ones(len(items),bool)),('short',short)]}
    out=dict(plan=digest(GRID/'plan.json'),n=341,recordings=172,short=int(short.sum()),names=NAMES,summary=means,per=per,effects=effects)
    write(GRID/'results.json',out)
    np.savez_compressed(GRID/'per_query.npz',qids=qids,vids=vids,short=short,**cubes)
    md=['# 三个模块的验证集对照','',
        '固定 KAIST 候选与一个额外重叠窗检测器，分别开关输入门控、KAIST 边界精修和学习式重排。原分数合并代表三个模块都关闭。所有组合按分数降序，去除起止时间完全相同的区间。','',
        '341 条验证查询，172 段录音。首选和前十均以 IoU 至少为 0.7 判定。除平均 IoU 外均按百分数报告。短事件包含最长标注不超过 3 秒的 66 条查询。','']
    md+=report_rows(means,means,KEYS)+['','## 配对比较','']+report_changes(effects['all'],plan['contrasts'])
    md+=['','按三个检测器种子和十二个匹配种子取均值。原分数且无精修时只有三个不同输出。差值由未取整数据计算。95% 区间按录音配对重抽样 5,000 次，以已选权重为条件，多项探索比较未校正。']
    (GRID/'results.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    write(GRID/'COMPLETE.json',dict(plan=out['plan'],training=digest(GRID/'trained.json'),results=digest(GRID/'results.json'),
          code=digest(__file__),predictions=222,added_training=36))

if __name__=='__main__':
    validation()
