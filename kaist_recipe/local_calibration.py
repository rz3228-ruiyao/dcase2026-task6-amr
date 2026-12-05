"""Fit the two frozen-candidate local heads with matched updates and resumable validation windows."""
import os
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import random
import sys
import time

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"evaluation"))
from train_local import Split, LocalHead, batch_loss, match
from detector_io import KAIST, digest, hits70, prediction, seed_all, write_json, write_lines
from train_detector import save_atomic
from span_utils import span_cxw_to_xx

ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
RUN = ROOT/"runs/single_session"
COHORT = RUN/"castella_matched_v1"
VAL_F1 = ROOT/"runs/native/O23/2023/v1/val_wav_cuda171"
LABELS = ROOT/"manifests/official_35fcbaf"
CHECKPOINT = KAIST/"checkpoints/system3_seed2023.pth"


class FixedSplit:
    def __init__(self, split, rate, radius=10):
        self.radius=radius
        opt = SimpleNamespace(device="cpu", receipts=ROOT/"manifests/m2d2025_f32_v1/castella",
                              features=ROOT/"assets/castella/m2d2025_f32_v1", allow_partial=True,
                              train_qids=COHORT/"train.txt", val_qids=COHORT/"val.txt")
        self.source = Split(split, RUN/"F1_train" if split=="train" else VAL_F1,
                            LABELS/f"castella_{split}_release.jsonl", opt, digest(CHECKPOINT))
        self.ids = self.source.ids
        if self.ids != (COHORT/f"{split}.txt").read_text().splitlines():
            raise ValueError("Frozen cohort order differs")
        f1_source=self.source.run
        provenance=json.loads((f1_source/"manifest.json").read_bytes())
        if digest(f1_source/"features.json")!=provenance["feature_hashes_sha256"]:
            raise ValueError(f"F1 {split} feature hash table differs")
        frozen_features=json.loads((f1_source/"features.json").read_bytes())
        for group, keys in (("audio_1hz",{self.source.gt[q]["vid"] for q in self.ids}),
                            ("text",{"qid"+q for q in self.ids})):
            for key in keys:
                if frozen_features[f"{group}/{key}.npz"]!=digest(opt.features/group/(key+".npz")):
                    raise ValueError(f"Frozen {split} F1 input changed: {group}/{key}")
        acc = {k:[] for k in ("h","cw","scores","rank","memory","audio","length","duration")}
        self.cpu_cache = []
        self.audio_index = []
        recordings = {}
        for q in self.ids:
            f1, (anchor, mid), truth = self.source.load(q)
            self.cpu_cache.append({k:f1[k] for k in ("cw","scores")})
            for key in ("h","cw","scores","rank"):
                acc[key].append(f1[key])
            m = f1["memory"][f1["valid"].bool()][:len(anchor)]
            if len(m)!=len(anchor):
                raise ValueError(f"F1 grid for {q}")
            if rate==2:
                dense = m.new_empty((2*len(m)-1,m.shape[1]))
                dense[::2],dense[1::2] = m,(m[:-1]+m[1:])*.5
                m = dense
            acc["memory"].append(m)
            acc["length"].append(len(m))
            acc["duration"].append(truth["duration"])
            vid = truth["vid"]
            if vid not in recordings:
                recordings[vid]=len(recordings)
                audio=anchor
                if rate==2:
                    audio=anchor.new_empty((len(m),anchor.shape[1]))
                    audio[::2],audio[1::2]=anchor,mid
                acc["audio"].append(F.normalize(audio,dim=-1))
            self.audio_index.append(recordings[vid])
        self.source.cached.clear()
        self.audio_index = torch.tensor(self.audio_index,device="cuda")
        self.data = {k:pad_sequence(v,batch_first=True).cuda() if k in ("memory","audio")
                     else torch.stack(v).cuda() if k in ("h","cw","scores","rank")
                     else torch.tensor(v,device="cuda") for k,v in acc.items()}
        self.static_matches = {}

    def matches(self, epoch, seed):
        result = []
        for i,q in enumerate(self.ids):
            truth=self.source.gt[q]
            if i not in self.static_matches:
                slots,target,indices=match(self.cpu_cache[i],truth,seed,epoch)
                row=(slots.tolist(),target,indices)
                if len(truth["relevant_windows"])<=5:
                    self.static_matches[i]=row
            else:
                row=self.static_matches[i]
            result.append(row)
        return result

    def forward(self, head, indices, rate):
        d=self.data
        device=d["cw"].device
        ix=torch.as_tensor(indices,device=device)
        cw,h=d["cw"][ix],d["h"][ix]
        duration=d["duration"][ix,None]
        n=d["length"][ix,None]
        memory=d["memory"][ix]+head.proj(d["audio"][self.audio_index[ix]])
        bounds=span_cxw_to_xx(cw)*duration[...,None]
        # Centers are exactly 0.5 + k/rate; left search gives ceil((edge-.5)*rate).
        def locate(edge):
            return ((edge.clamp_min(0).minimum(duration)-.5)*rate).ceil().long().clamp_min(0).minimum(n)
        margin=(0.5*cw[...,1]*duration).clamp(5,20) if self.radius=="adaptive" else self.radius
        lo,hi=locate(bounds[...,0]-margin),locate(bounds[...,1]+margin)
        empty=hi<=lo
        nearest=((cw[...,0]*duration-.5)*rate-.5).ceil().long().clamp_min(0).minimum(n-1)
        lo=torch.where(empty,nearest,lo)
        count=torch.where(empty,1,hi-lo)
        offsets=torch.arange(int(count.max()),device=device)
        ix_time=(lo[...,None]+offsets).clamp_max(memory.size(1)-1)
        context=memory[torch.arange(len(ix),device=device)[:,None,None],ix_time]
        table=head.cascade.rel_pos_emb.weight
        sec=(offsets/rate).clamp_max(len(table)-1)
        pos=torch.lerp(table[sec.long()],table[(sec.long()+1).clamp_max(len(table)-1)],(sec-sec.long())[:,None])
        v=(context+pos).flatten(0,1)
        q=h.flatten(0,1)[:,None]
        mask=(offsets>=count[...,None]).flatten(0,1)
        for layer in head.cascade.layers:
            q=layer(q,v,mask)
        updated=cw+head.cascade.delta_scale*head.cascade.delta_head(q[:,0]).tanh().reshape_as(cw)
        return torch.stack((updated[...,0].clamp(0,1),updated[...,1].clamp(.001,1)),dim=-1),empty.sum()


@torch.no_grad()
def validate(head, split, rate):
    head.eval()
    preds,raw = [],[]
    r1=oracle=fallback=0
    for i in range(0,len(split.ids),32):
        ids=list(range(i,min(i+32,len(split.ids))))
        outputs,empty=split.forward(head,ids,rate)
        fallback+=int(empty)
        outputs=outputs.cpu()
        ranks,scores=split.data["rank"][ids].cpu(),split.data["scores"][ids].cpu()
        for j,k in enumerate(ids):
            truth=split.source.gt[split.ids[k]]
            p,v=prediction(truth,outputs[j],scores[j],ranks[j],truth["duration"])
            a,b=hits70(p,truth)
            r1+=a
            oracle+=b
            preds.append(p)
            raw.append(dict(qid=truth["qid"],vid=truth["vid"],duration=truth["duration"],rank_to_slot=ranks[j].tolist(),pred_relevant_windows=v))
    return preds,raw,r1,oracle,fallback


def fit(rate, until, seed, radius=10, arm=None):
    seed_all(seed)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    train,val=FixedSplit("train",rate,radius),FixedSplit("val",rate,radius)
    head=LocalHead(CHECKPOINT).cuda()
    optimizer=torch.optim.AdamW(head.parameters(),lr=8e-5,weight_decay=1e-4)
    out=RUN/(arm or ("L1C" if rate==1 else "L2R"))
    out.mkdir(exist_ok=True)
    cfg=dict(rate=rate,seed=seed,batch=32,precision="FP32",epochs=200,lr=8e-5,weight_decay=1e-4,
             parameters=sum(p.numel() for p in head.parameters()),parent_sha=digest(CHECKPOINT),
             code_sha=digest(__file__),train=train.source.coverage,val=val.source.coverage,
             qids={"train":train.ids,"val":val.ids})
    if arm:
        cfg.update(radius=radius,head_code_sha=digest(HERE.parent/"evaluation/train_local.py"))
        baseline=json.loads((RUN/"L1C/config.json").read_bytes())
        if (baseline["code_sha"]!="4b63c094076094acf163d07e5fe7c231d11e45485543ab6e3cfc64bb269138d8" or
            any(cfg[k]!=v for k,v in baseline.items() if k!="code_sha")):
            raise ValueError("Width-only comparison no longer matches L1C")
    prior=out/"config.json"
    if prior.exists() and json.loads(prior.read_bytes())!=cfg:
        raise ValueError("Local inputs or configuration changed")
    write_json(prior,cfg)
    start,best,best_epoch=0,-1,0
    head.eval()
    with torch.no_grad():
        batch_out,_=val.forward(head,[0,1,2],rate)
        for i in range(3):
            cache,features,truth=val.source.load(val.ids[i])
            single,_=head({k:v.cuda() for k,v in cache.items()},*[x.cuda() for x in features],truth["duration"],rate,radius)
            torch.testing.assert_close(single,batch_out[i],rtol=1e-5,atol=2e-6)
    if (out/"last.pth").is_file():
        ck=torch.load(out/"last.pth",map_location="cpu",weights_only=True)
        head.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        torch.cuda.set_rng_state(ck["rng"])
        start,best,best_epoch=ck["epoch"],ck["best"],ck["best_epoch"]
    for e in range(start+1,until+1):
        begin=time.monotonic()
        matches=train.matches(e,seed)
        order=list(range(len(train.ids)))
        random.Random(f"{seed}/{e}/order").shuffle(order)
        head.train()
        for i in range(0,len(order),32):
            ids=order[i:i+32]
            output,_=train.forward(head,ids,rate)
            predicted=torch.cat([output[j,matches[k][0]] for j,k in enumerate(ids)])
            target=torch.cat([matches[k][1] for k in ids]).cuda()
            loss=batch_loss(predicted,target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),.1,error_if_nonfinite=True)
            optimizer.step()
        preds,raw,r1,oracle,fallback=validate(head,val,rate)
        folder=out/f"epoch_{e:03d}"
        folder.mkdir(exist_ok=True)
        write_lines(folder/"val_preds.jsonl",preds)
        write_lines(folder/"continuous.jsonl",raw)
        write_lines(folder/"matches.jsonl",(dict(qid=train.ids[k],slot_id=matches[k][0],gt_index=matches[k][2]) for k in order))
        m=dict(epoch=e,n=len(preds),r1_hits=r1,oracle10_hits=oracle,R1_at_07=100*r1/len(preds),
               fallback_crops=fallback,seconds=time.monotonic()-begin,steps=(len(order)+31)//32,
               matches_sha256=digest(folder/"matches.jsonl"))
        write_json(folder/"metrics.json",m)
        if r1>best:
            best,best_epoch=r1,e
            save_atomic(out,"best.pth",dict(epoch=e,model=head.state_dict(),hits=best))
        if e in (20,40,200):
            import shutil
            path=out/f"best_first{e}.pth"
            shutil.copyfile(out/"best.pth",path)
            best_pred=out/f"epoch_{best_epoch:03d}"/"val_preds.jsonl"
            write_json(out/f"calibration_{e}.json",dict(horizon=e,best_epoch=best_epoch,best_hits=best,n=len(preds),current=m,
                       model=path.name,model_sha256=digest(path),best_predictions=str(best_pred),predictions_sha256=digest(best_pred),
                       current_predictions=str(folder/"val_preds.jsonl")))
        save_atomic(out,"last.pth",dict(epoch=e,model=head.state_dict(),optimizer=optimizer.state_dict(),
                    rng=torch.cuda.get_rng_state(),best=best,best_epoch=best_epoch))
        write_json(out/"progress.json",dict(completed_epochs=e))
        print(json.dumps(m),flush=True)
        if (HERE/"STOP_REQUESTED").is_file():
            return


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("rate",type=int,choices=(1,2))
    p.add_argument("until",type=int,choices=(20,40,200))
    p.add_argument("--seed",type=int,default=2023)
    args=p.parse_args()
    fit(args.rate,args.until,args.seed)
