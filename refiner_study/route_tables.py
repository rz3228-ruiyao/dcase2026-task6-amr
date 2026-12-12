"""Rebuild the discussion tables from completed, local experiment outputs."""
import json, hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'task6_seedcheck'
REPORT=ROOT/'reports'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def results(folder):
    root=RUNS/folder
    p=root/'results.json'
    info=read(root/'COMPLETE.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==info['results']
    return read(p)

def delta(v,reverse=False):
    if 'delta_pp' in v:
        x=v['delta_pp']
        lo,hi=v['recording_ci95_pp']
    else:
        x=v['pp']
        lo,hi=v['ci95']
    if reverse: x,lo,hi=-x,-hi,-lo
    return f'{x:+.2f} | [{lo:+.2f}, {hi:+.2f}]'

def internal():
    z=results('refiner_v1')
    x=read(RUNS/'paired_v2/paired.json')
    y=read(RUNS/'paired_v2/interaction.json')
    assert z['n']==x['queries']==341 and x['runs']==324
    a=['## 精修头内部消融','',
       '只精修原始 KAIST 的候选，保持原来的排序和重复项。每行 12 个种子。变化以完整精修头为基准。','',
       '|精修设置|首选命中率|短事件首选|前十命中率|mAP|变化（百分点）|95% 区间|',
       '|---|---:|---:|---:|---:|---:|---:|']
    labels=['完整双尺度精修','只留 0.5 秒半窗','只留 1.2 秒半窗','屏蔽两路内外差值','屏蔽文本注意力输出',
            '用重复的 1 Hz 特征替代 160 毫秒特征','只用 gIoU 与 5 倍 L1','只用交叉熵']
    for i,name in enumerate(labels,1):
        v=z['summary'][f'D{i}']
        change=delta(z['contrasts'][f'D1-D{i}']['main'],True) if i>1 else '— | —'
        a.append(f"|{name}|{v['r1_07']:.2f}|{v['short_r1_07']:.2f}|{v['r10_07']:.2f}|{v['mAP']:.2f}|{change}|")
    a+=['','去掉文本引导降幅最大。只保留大窗口、只用交叉熵时变化较小，区间都包含零。此处用原始 KAIST 排序，不能把某行的变化直接当作完整系统的变化。','',
        '## 重排器内部消融','',
        '每行使用 12 个种子。输入为原始 KAIST 候选，关闭精修，不加额外检测器。变化以完整重排器为基准。','',
        '|重排设置|首选命中率|短事件首选|前十命中率|mAP|变化（百分点）|95% 区间|',
        '|---|---:|---:|---:|---:|---:|---:|']
    names={'base':'完整重排器','list':'改用列表排序损失','zero6':'去掉六项辅助特征','noset':'去掉候选自注意力',
           'notext':'去掉文本交叉注意力','inside':'只保留区间内特征','m2d':'改用 M2D-CLAP 特征',
           'both':'拼接编码器和 M2D-CLAP 特征','w1':'边界半宽改为 1 秒','w4':'边界半宽改为 4 秒',
           'decoder':'只留解码器候选','saliency':'只留显著性候选'}
    for k,name in names.items():
        v=x['kaist_only'][k]['rr']
        change=delta(x['kaist_contrasts'][k]['all']) if k!='base' else '— | —'
        a.append(f"|{name}|{v['r1']:.2f}|{v['srate']:.2f}|{100*v['t10']/341:.2f}|{v['ap']:.2f}|{change}|")
    a+=['','两类候选互补。去掉任一类候选都明显降低首选命中率。这里只屏蔽重排器的文本交叉注意力时，六项辅助特征仍可使用文本信息。','',
        '## 额外检测器的时间窗口与输入门控','',
        '下表不启用精修。单独检测器按 3 个种子平均。合并后使用 KAIST 和额外检测器的候选，重排结果按 36 次平均。','',
        '|检测器|单独使用首选命中率|合并后重排首选命中率|合并后重排 mAP|','|---|---:|---:|---:|']
    v=y['all_seeds']['all']['0.7']
    r=x['results']['all']
    for k,b,name in [('K','plain','普通窗'),('KG','plain_gate','普通窗＋门控'),('R','overlap','重叠窗'),('RG','overlap_gate','重叠窗＋门控'),('R0',None,'重叠窗，重排器去掉六项辅助特征')]:
        rate=f"{v[b]['mean_pp']:.2f}" if b else '同重叠窗'
        a.append(f"|{name}|{rate}|{r['validation_r1_pct'][k]:.2f}|{r['validation_map_pct'][k]:.2f}|")
    a+=['','|配对比较|首选变化（百分点）|95% 区间|','|---|---:|---:|']
    for k,name in [('plain_gain','单独普通窗加门控'),('overlap_gain','单独重叠窗加门控'),('interaction','重叠窗与普通窗的门控增益之差，单独检测器')]:
        lo,hi=v[k]['cluster_ci95']
        a.append(f"|{name}|{v[k]['mean_pp']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|")
    for k,name in [('ordinary_160','合并重排后，普通窗加门控'),('overlap_160','合并重排后，重叠窗加门控'),
                   ('overlap_without_160','关闭门控，普通窗改重叠窗'),('overlap_with_160','开启门控，普通窗改重叠窗'),
                   ('interaction','重叠窗与普通窗的门控增益之差，合并重排后'),('six_features_on_overlap','无门控重叠窗，重排器加入六项辅助特征')]:
        a.append(f"|{name}|{delta(r['contrasts'][k]['all'])}|")
    return a


def combined():
    z=results('refiner_v1')
    val=results('route_grid_v1')
    test=results('route_devtest_v1')
    assert test['reproduced']==97 and test['sizes']['full']['n']==1347
    names=val['names']
    vm=val['summary']
    tm=test['summary']['full']
    ts=test['summary']['common']
    full=test['effects']['full']
    partial=test['effects']['full_short']
    allv=val['effects']['all']
    major=['011','101','111']
    grid=['000','010','100','110','001']+major
    mainpairs=['011-101','111-101','111-011']
    pairs=['001-000','011-010','101-100','111-110','011-001','111-101','101-001','111-011','011-101','111-001']
    def difference(k):
        a,b=k.split('-')
        return names[a]+' 减 '+names[b]
    def row(name,v):
        return f"|{name}|{v['n']}|{v['r1_07']:.2f}|{v['r1_05']:.2f}|{v['r10_07']:.2f}|{v['mAP']:.2f}|{v['mean_iou']:.4f}|{v['short_r1_07']:.2f}|"
    header=['|方案|运行次数|首选命中率|首选（IoU 0.5）|前十命中率|mAP|平均 IoU|短事件首选|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    a=['# Task 6 三套方案与消融结果','',
       '组内讨论用 · 2026 年 12 月 12 日 · CASTELLA','',
       '三套方案都保留 KAIST System 3 和额外的重叠窗检测器。输入门控对应提案第一条路线，在额外检测器的输入端使用约 160 毫秒的细粒度特征。新精修头在 KAIST 给出候选后调整起止时间，接入位置与提案第二条路线中的解码器内部融合不同。','',
       '主指标为第一名候选与任一标注的 IoU 达到 0.7 的查询比例。前十沿用同一阈值。除平均 IoU 外，表中各项命中率和 mAP 的单位均为 %。变化均为百分点，由未舍入值计算。','',
       '## 怎样理解这次消融','',
       '**重排贡献最大。** 从三者合用的系统去掉重排，开发测试首选命中率下降 6.06 个百分点。精修在原始 KAIST 上提高 2.46 个百分点。启用额外检测器和重排后，精修的增益缩小到 0.76 至 0.85 个百分点。','',
       '**保留门控，再加精修。** 在 1,347 条开发测试查询中，每次平均多答对 58.11 条，同时有 47.83 条从命中变成未命中，净增 10.28 条。首选提高 0.76 个百分点，95% 区间为 [0.09, 1.45]。验证集同方向，但区间包含零。','',
       '**用精修替换门控。** 平均提高 0.74 个百分点，开发测试 95% 区间为 [−0.02, 1.51]。36 次配对里有 32 次提高，但这些运行共用同一批录音。直接比较仍不能确认替换的优势。已有重排和精修时，加门控仅提高 0.02 个百分点。','',
       '短事件上，现有门控与重排系统加精修后，验证集提高 3.75 个百分点，开发测试提高 1.22 个百分点，后者区间包含零。答辩时需保留这一区别。','',
       '## 三套主方案','',
       '|方案|验证首选|开发测试首选|开发测试前十|开发测试 mAP|开发测试短事件首选|仅有音频查询的首选|',
       '|---|---:|---:|---:|---:|---:|---:|']
    for k in major:
        v=tm[k]
        a.append(f"|{names[k]}|{vm[k]['r1_07']:.2f}|{v['r1_07']:.2f}|{v['r10_07']:.2f}|{v['mAP']:.2f}|{v['short_r1_07']:.2f}|{ts[k]['r1_07']:.2f}|")
    a+=['','|两方案比较|验证变化|95% 区间|开发测试变化|95% 区间|开发测试胜 / 平 / 负|',
        '|---|---:|---:|---:|---:|---:|']
    for k in mainpairs:
        r=full[k]['first']
        w=' / '.join(map(str,r['wins_ties_losses']))
        a.append(f"|{difference(k)}|{delta(allv[k]['first'])}|{delta(r)}|{w}|")
    a+=['','每套方案跑 3 个检测器种子 × 12 个配对种子。表中为 36 次单模型运行的均值。胜平负按同一组种子下首选命中数比较，多次运行共享数据和权重。置信区间按录音配对重抽样。','']


    a+=['## 从三者一起逐项去掉一个模块','',
        '|去掉的模块|验证变化|95% 区间|开发测试变化|95% 区间|开发测试 mAP 变化|',
        '|---|---:|---:|---:|---:|---:|']
    for pair,label in [('111-110','重排'),('111-101','边界精修'),('111-011','输入门控')]:
        a.append(f"|{label}|{delta(allv[pair]['first'],True)}|{delta(full[pair]['first'],True)}|{-full[pair]['mAP_pp']:+.2f}|")
    a+=['','## 八种开关组合','',
        '关闭精修时使用原始 KAIST 边界。开启精修时只改 KAIST 两类候选，并为新边界重算重排特征。启用重排的组合都使用各自对应的重排器。关闭重排时直接比较原分数，各来源未另行校准。全部组合按分数降序去除起止时间相同的区间，取前十。','',
        '### 验证集，341 条查询','']+header+[row(names[k],vm[k]) for k in grid]
    a+=['','### 开发测试，1,347 条查询','']+header+[row(names[k],tm[k]) for k in grid]
    a+=['','### 模块贡献与短事件','',
        '下表的变化均为前者减后者。短事件指一条查询中最长标注不超过 3 秒。','',
        '|比较|开发测试首选变化|95% 区间|验证短事件首选变化|95% 区间|开发测试短事件首选变化|95% 区间|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k in pairs:
        a.append(f"|{difference(k)}|{delta(full[k]['first'])}|{delta(val['effects']['short'][k]['first'])}|{delta(partial[k]['first'])}|")
    a+=['','## 仅使用 KAIST System 3 的候选','',
        '原始 KAIST 和保持原始顺序的精修沿用发布版前十，保留重复项。其他各行都对相同区间去重。保留重排分数的方案先对原始区间评分，之后更新边界。后两种方案在精修后重算特征。','',
        '|方法|验证首选|开发测试首选|开发测试前十|开发测试 mAP|开发测试短事件首选|','|---|---:|---:|---:|---:|---:|']
    for k in ['A0','D1','A1','E1','E2','E3']:
        v=tm[k]
        m=z['summary']['D0' if k=='A0' else k]
        a.append(f"|{names[k]}|{m['r1_07']:.2f}|{v['r1_07']:.2f}|{v['r10_07']:.2f}|{v['mAP']:.2f}|{v['short_r1_07']:.2f}|")
    a+=['','|配对比较|开发测试首选变化|95% 区间|','|---|---:|---:|']
    for k in ['D1-A0','A1-A0','E1-A1','E2-A1','E3-A1','E2-E1','E3-E2']:
        a.append(f"|{difference(k)}|{delta(full[k]['first'])}|")
    a+=['','---','','以下内部消融均为验证集结果。','']+internal()


    a+=['','## 口径与核验','',
        '- 使用本地统一的音频特征和文本投影。训练集为 2,069 条查询。验证集为 172 段录音的 341 条查询，其中短事件 66 条。精修和重排分别训练 15 轮和 20 轮，使用验证集首次达到最高首选命中数的权重。',
        '- 训练候选由检测器和精修器在各自训练数据上生成。验证集同时用于选择轮次。七项精修内部消融只在验证集上比较，开发测试按事先固定的八组系统组合和八组独立对照统一评分。',
        f"- 开发测试共有 566 段录音、1,347 条查询，其中短事件 {test['sizes']['full_short']['n']} 条。14 条缺音频的查询在每种方案里均回退到原始 KAIST 排序。有音频的共同子集为 1,333 条。",
        '- 先平均每条查询的配对种子差异，再按录音配对重抽样 5,000 次。区间以已选权重为条件，未计入另选种子或轮次的影响。多个对照与短事件结果均未做多重比较校正。区间包含零时，无法确认差异方向。',
        '- 36 次新增训练均已完成。首次验证汇总进程异常退出，随后在独立 CPU 进程中用同一脚本重算。12 个精修器和 96 个重排器的验证输出均与原记录一致。',
        '- 97 份既有开发测试预测此前已评分，因而这次扩展包含已知的历史对照。三套方案和对照在本轮评分前确定。新增 192 份预测后，289 份全部封存并统一评分，原有 97 份逐项复现。','',
        '## 可复查文件','',
        '- [补跑清单和预计时间](Task6_答辩实验补跑清单.md) · [开发测试方案记录](../task6_seedcheck/route_devtest_v1/plan.json)',
        '- [八种组合的验证结果](../task6_seedcheck/route_grid_v1/results.md) · [开发测试所有配对差值及交互作用](../task6_seedcheck/route_devtest_v1/results.md)',
        '- [重排器和输入门控消融](../task6_seedcheck/paired_v2/paired.json) · [单独检测器消融](../task6_seedcheck/paired_v2/interaction.json) · [精修消融](../task6_seedcheck/refiner_v1/results.json)',
        '- [开发测试逐次指标](../task6_seedcheck/route_devtest_v1/results.json) · [最终校验记录](../task6_seedcheck/route_devtest_v1/COMPLETE.json) · [交接记录](../TASK6_DEVTEST_HANDOUT.md)']
    return a

if __name__=='__main__':
    (REPORT/'Task6_三套方案与消融结果.md').write_text('\n'.join(combined())+'\n',encoding='utf8')
