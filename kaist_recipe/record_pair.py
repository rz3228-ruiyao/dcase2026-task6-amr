"""Register a completed diagnostic window with source files and measured job times."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from remaining_stages import HERE,RUN


def work_seconds(name):
    total=0
    for p in (RUN/"joblog").glob(name+"-2*.jsonl"):
        events=[json.loads(line) for line in p.read_bytes().splitlines() if line.endswith(b"}")]
        starts=[e["utc"] for e in events if e["status"]=="running"]
        ends=[e["utc"] for e in events if e["status"]=="finished"]
        if starts and ends:
            total+=(datetime.fromisoformat(ends[-1])-datetime.fromisoformat(starts[0])).total_seconds()
    return total


def record(name,reference,window,decision):
    d=RUN/"diagnostics"/f"{name}_vs_{reference}_{window}"
    sel=json.loads((d/"selection.json").read_bytes())
    a,b=sel["candidate"],sel["reference"]
    delta=sel["all"]["r1_07"]
    short=sel["short_1_3"]
    ci=delta["ci95"]
    tag=f"<!-- paired-{d.name} -->"
    file=HERE/"训练记录.md"
    doc=file.read_text(encoding="utf8")
    if tag in doc:
        return
    cost=f"{name} 已结束的 GPU 作业累计 {work_seconds(name)/60:.2f} 分钟"
    if reference in ("D0","L1C"):
        cost+=f"，对照 {reference} {work_seconds(reference)/60:.2f} 分钟"
    rlabel=f"第 {b['epoch']} 轮" if reference!="L1O" else "冻结参照"
    line=(f"{tag}\n**{name} 对 {reference}，前 {window} 轮。** 同一 1,100/338 查询，"
          f"最佳首选命中 {a['hits']}（第 {a['epoch']} 轮）对 {b['hits']}（{rlabel}），"
          f"差 {delta['delta']:+.2f} pp，录音配对 95% 区间 [{ci[0]:+.2f}, {ci[1]:+.2f}]；"
          f"Oracle 命中 {a['oracle']} 对 {b['oracle']}，1–3 秒起止 MAE 分别差 "
          f"{short['start_mae']['delta']:+.2f}、{short['end_mae']['delta']:+.2f} 秒。"
          f"{cost}。{decision} [选模与统计]({(d/'selection.json').as_posix()}) · "
          f"[同轮曲线]({(d/'curves.jsonl').as_posix()}) · [配对预测]({(d/'paired_predictions.jsonl').as_posix()})")
    mark="<!-- live-status -->"
    doc=doc.replace(mark,line+"\n\n"+mark,1)
    tmp=file.with_suffix(".record.tmp")
    tmp.write_text(doc,encoding="utf8")
    tmp.replace(file)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate")
    p.add_argument("reference")
    p.add_argument("window",type=int)
    p.add_argument("decision")
    args=p.parse_args()
    record(args.candidate,args.reference,args.window,args.decision)
