"""Train Q1 on the fixed L1O geometry, retaining both beta traces and window checkpoints."""
import argparse
from pathlib import Path
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

from local_calibration import HERE, RUN, LABELS, COHORT, VAL_F1, seed_all, write_json, save_atomic, digest
sys.path.insert(0,str(HERE.parent))
from quality_rank import read_split, ranked, export


def publish(dest,predictions,order,scores):
    tmp=dest.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    export(tmp,predictions,order,scores)
    os.replace(tmp,dest)


def main(until):
    seed_all(2023)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    train=read_split(RUN/"F1_train",LABELS/"castella_train_release.jsonl",COHORT/"train.txt")
    val=read_split(VAL_F1,LABELS/"castella_val_release.jsonl",COHORT/"val.txt")
    for split,ds in (("train",train),("val",val)):
        if [r["qid"] for r in ds[3]]!=(COHORT/f"{split}.txt").read_text().splitlines():
            raise ValueError(f"{split} order changed")
    x,y=train[0].cuda(),torch.from_numpy(train[2]).float().cuda()
    v,fg,target,pred,val_meta=val
    v=v.cuda()
    model=nn.Sequential(nn.LayerNorm(256,elementwise_affine=False),nn.Linear(256,64),nn.ReLU(),nn.Linear(64,1)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    out=RUN/"Q1"
    out.mkdir(exist_ok=True)
    hits,order,scores=ranked(fg,np.ones_like(fg),0,target)
    publish(out/"fixed_preds.jsonl",pred,order,scores)
    cfg=dict(seed=2023,batch=32,precision="FP32",beta=[.5,1],epochs=200,lr=1e-4,
             train=train[4],val=val_meta,code_sha=digest(__file__),source_sha=digest(HERE.parent/"quality_rank.py"),
             fixed_sha=digest(out/"fixed_preds.jsonl"),baseline_hits=hits,oracle=int((target.max(1)>=.7).sum()),
             qids={s:(COHORT/f"{s}.txt").read_text().splitlines() for s in ("train","val")})
    if (out/"config.json").exists() and json.loads((out/"config.json").read_bytes())!=cfg:
        raise ValueError("Q1 inputs changed")
    write_json(out/"config.json",cfg)
    best,start,best_epoch=-1,0,0
    if (out/"last.pth").exists():
        ck=torch.load(out/"last.pth",map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["rng"])
        start,best,best_epoch=ck["epoch"],ck["best"],ck["best_epoch"]
    for epoch in range(start+1,until+1):
        begin=time.monotonic()
        model.train()
        for ix in torch.randperm(len(x),device="cuda").split(32):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(x[ix]).squeeze(-1),y[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            quality=model(v).squeeze(-1).sigmoid().cpu().numpy()
        choices={b:ranked(fg,quality,b,target) for b in (.5,1.)}
        beta=max(choices,key=lambda b:choices[b][0])
        hit,order,scores=choices[beta]
        folder=out/f"epoch_{epoch:03d}"
        folder.mkdir(exist_ok=True)
        publish(folder/"val_preds.jsonl",pred,order,scores)
        np.save(folder/"quality.npy",quality,allow_pickle=False)
        m=dict(epoch=epoch,beta=beta,hits_by_beta={str(b):c[0] for b,c in choices.items()},
               n=len(pred),r1_hits=hit,oracle10_hits=cfg["oracle"],R1_at_07=100*hit/len(pred),
               seconds=time.monotonic()-begin)
        write_json(folder/"metrics.json",m)
        if hit>best:
            best,best_epoch=hit,epoch
            save_atomic(out,"best.pth",dict(model=model.state_dict(),epoch=epoch,beta=beta,hits=best))
        if epoch in (20,40,200):
            name=f"best_first{epoch}.pth"
            shutil.copyfile(out/"best.pth",out/name)
            best_p=out/f"epoch_{best_epoch:03d}/val_preds.jsonl"
            write_json(out/f"calibration_{epoch}.json",dict(horizon=epoch,best_hits=best,best_epoch=best_epoch,
                       n=len(pred),current=m,model=name,model_sha256=digest(out/name),best_predictions=str(best_p),
                       predictions_sha256=digest(best_p),current_predictions=str(folder/"val_preds.jsonl")))
        save_atomic(out,"last.pth",dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                    epoch=epoch,best=best,best_epoch=best_epoch))
        write_json(out/"progress.json",dict(completed_epochs=epoch))
        print(json.dumps(m),flush=True)
        if (HERE/"STOP_REQUESTED").is_file():
            return


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("until",type=int,choices=(20,40,200))
    main(parser.parse_args().until)
