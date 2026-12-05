"""Matched, fixed-beta experiments on frozen L1O candidates and their quality scores."""
import argparse
from pathlib import Path
import json
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rank_calibration import RUN, COHORT, LABELS, VAL_F1, HERE, read_split, ranked, publish
from local_calibration import seed_all, digest, write_json, save_atomic

ARMS=("Q1sqrt","Q1Pair","Q1Regions","Q1Set","Q1RegionsPair")


def original_head():
    return nn.Sequential(nn.LayerNorm(256,elementwise_affine=False),nn.Linear(256,64),nn.ReLU(),nn.Linear(64,1))


class Regions(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(256,16,bias=False)
        self.head=nn.Sequential(nn.LayerNorm(320,elementwise_affine=False),nn.Linear(320,32),nn.ReLU(),nn.Linear(32,1))

    def forward(self, inputs):
        parts=self.proj(inputs[:,:,1:]).flatten(2)
        return self.head(torch.cat((inputs[:,:,0],parts),dim=-1))


class SlotSet(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=original_head()
        self.down=nn.Linear(64,32,bias=False)
        self.attn=nn.MultiheadAttention(32,4,dropout=0,batch_first=True)
        self.up=nn.Linear(32,64,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,z):
        hidden=self.base[2](self.base[1](self.base[0](z)))
        small=self.down(hidden)
        context,_=self.attn(small,small,small,need_weights=False)
        return self.base[3](hidden+self.up(context))


def region_inputs(folder,ids):
    index={r["qid"]:r for r in map(json.loads,(folder/"index.jsonl").read_bytes().splitlines())}
    data=[]
    empty=np.zeros(4,dtype=int)
    for q in ids:
        row=index[q]
        duration=row["duration"]
        with np.load(folder/row["file"]) as f:
            mem=f["memory"][f["valid"].astype(bool)]
            centers=f["centers"][None,:]
            cw=f["refined"]
            a=np.clip((cw[:,0]-cw[:,1]/2)*duration,0,duration)
            b=np.clip((cw[:,0]+cw[:,1]/2)*duration,0,duration)
            mid=(a+b)/2
            blocks=[f["h"]]
            for k,(left,right) in enumerate(((np.maximum(0,a-10),a),(a,mid),(mid,b),(b,np.minimum(duration,b+10)))):
                mask=(centers>=left[:,None]) & (centers<right[:,None])
                count=mask.sum(1,keepdims=True)
                empty[k]+=np.sum(count==0)
                pooled=mask.astype(np.float32)@mem / np.maximum(1,count).astype(np.float32)
                blocks.append(pooled)
            data.append(np.stack(blocks,axis=1))
    return torch.from_numpy(np.stack(data)),empty.tolist()


def pair_loss(logits,foreground,iou):
    # Ranking is trained on the same fused score used at validation.
    fused=foreground*logits.sigmoid().sqrt()
    positive=iou>=.7
    negative=~positive
    neg=fused.detach().masked_fill(~negative,-torch.inf).argmax(dim=1,keepdim=True)
    pairs=F.softplus((fused.gather(1,neg)-fused)/.1)
    per_query=(pairs*positive).sum(1)/positive.sum(1).clamp_min(1)
    return (per_query*negative.any(1)).mean()


def main(arm):
    seed_all(2023)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    src=[RUN/"F1_train",VAL_F1]
    splits=("train","val")
    ids=[(COHORT/f"{s}.txt").read_text().splitlines() for s in splits]
    train,val=[read_split(f,LABELS/f"castella_{s}_release.jsonl",COHORT/f"{s}.txt") for s,f in zip(splits,src)]
    q1=json.loads((RUN/"Q1/config.json").read_bytes())
    for ds,s,keys in zip((train,val),splits,ids):
        if keys!=[r["qid"] for r in ds[3]] or ds[4]!=q1[s]:
            raise ValueError(f"Archived Q1 input identity mismatch: {s}")
    replay=arm=="Q1sqrt"
    regional=arm in ("Q1Regions","Q1RegionsPair")
    paired=arm in ("Q1Pair","Q1RegionsPair")
    x,v=train[0],val[0]
    empty={}
    if regional:
        (x,empty["train"]),(v,empty["val"])=[region_inputs(f,keys) for f,keys in zip(src,ids)]
    x,v=x.cuda(),v.cuda()
    t=torch.from_numpy(train[2]).float().cuda()
    fg=torch.from_numpy(train[1]).cuda()
    model=(Regions() if regional else SlotSet() if arm=="Q1Set" else original_head()).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    if arm=="Q1Set":
        with torch.no_grad():
            perm=torch.arange(9,-1,-1,device="cuda")
            torch.testing.assert_close(model(v[:2,perm]),model(v[:2])[:,perm])
    out=RUN/arm
    out.mkdir(exist_ok=True)
    cfg=dict(arm=arm,seed=2023,epochs=200,batch=32,precision="FP32",beta=.5,
             loss="soft-IoU BCE",pair_weight=.25 if paired else 0,pair_temperature=.1,
             negatives="highest current fused score below IoU 0.7 per query; earliest slot on ties",
             all_positive_slots=True,parameters=sum(p.numel() for p in model.parameters()),
             empty_regions=empty,train=train[4],val=val[4],qids=dict(zip(splits,ids)),
             code_sha=digest(__file__),baseline_config_sha=digest(RUN/"Q1/config.json"),
             inputs_sha=digest(HERE.parent/"quality_rank.py"))
    if (out/"config.json").exists() and json.loads((out/"config.json").read_bytes())!=cfg:
        raise ValueError("Priority experiment inputs or configuration changed")
    write_json(out/"config.json",cfg)
    pred=val[3]
    target=val[2]
    oracle=int((target.max(1)>=.7).sum())
    start,best,best_epoch=0,-1,0
    if (out/"last.pth").exists() and not replay:
        ck=torch.load(out/"last.pth",map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["rng"])
        start,best,best_epoch=ck["epoch"],ck["best"],ck["best_epoch"]
    for e in range(start+1,201):
        begin=time.monotonic()
        if replay:
            quality=np.load(RUN/f"Q1/epoch_{e:03d}/quality.npy")
        else:
            model.train()
            for ix in torch.randperm(len(x),device="cuda").split(32):
                logits=model(x[ix]).squeeze(-1)
                loss=F.binary_cross_entropy_with_logits(logits,t[ix])
                if paired:
                    loss=loss+.25*pair_loss(logits,fg[ix],t[ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
                opt.step()
            model.eval()
            with torch.no_grad():
                quality=model(v).squeeze(-1).sigmoid().cpu().numpy()
        hits,order,scores=ranked(val[1],quality,.5,target)
        folder=out/f"epoch_{e:03d}"
        folder.mkdir(exist_ok=True)
        publish(folder/"val_preds.jsonl",pred,order,scores)
        if not replay:
            np.save(folder/"quality.npy",quality,allow_pickle=False)
        m=dict(epoch=e,n=len(pred),r1_hits=hits,oracle10_hits=oracle,R1_at_07=100*hits/len(pred),
               seconds=time.monotonic()-begin,steps=0 if replay else 35)
        write_json(folder/"metrics.json",m)
        if hits>best:
            best,best_epoch=hits,e
            if not replay:
                save_atomic(out,"best.pth",dict(epoch=e,model=model.state_dict(),hits=best,beta=.5))
        if e in (20,40,200):
            if replay:
                winner=RUN/"Q1"/f"best_first{e}.pth"
                old=torch.load(winner,map_location="cpu",weights_only=True)
                if old["epoch"]!=best_epoch or old["beta"]!=.5 or old["hits"]!=best:
                    raise ValueError(f"Original best checkpoint cannot reproduce frozen-beta selection through {e}")
                model.load_state_dict(old["model"])
                with torch.no_grad():
                    replay_quality=model(v).squeeze(-1).sigmoid().cpu().numpy()
                np.testing.assert_allclose(replay_quality,np.load(RUN/f"Q1/epoch_{best_epoch:03d}/quality.npy"),atol=1e-7)
            else:
                winner=out/f"best_first{e}.pth"
                shutil.copyfile(out/"best.pth",winner)
            path=out/f"epoch_{best_epoch:03d}/val_preds.jsonl"
            write_json(out/f"calibration_{e}.json",dict(horizon=e,n=len(pred),best_epoch=best_epoch,best_hits=best,
                       model=str(winner),model_sha256=digest(winner),best_predictions=str(path),
                       predictions_sha256=digest(path),current=m,current_predictions=str(folder/"val_preds.jsonl")))
        if not replay:
            save_atomic(out,"last.pth",dict(epoch=e,model=model.state_dict(),optimizer=opt.state_dict(),
                        rng=torch.cuda.get_rng_state(),best=best,best_epoch=best_epoch))
        write_json(out/"progress.json",dict(completed_epochs=e))
        if e in (1,20,40,200):
            print(json.dumps(m),flush=True)
        if (HERE/"STOP_REQUESTED").exists():
            return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=ARMS)
    main(p.parse_args().arm)
