"""Matched continuation of the released KAIST native detector with ten or twenty slots."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

from remaining_stages import HERE, ROOT, RUN, COHORT, STOP
sys.path.insert(0,str(HERE.parent/"runner"))
from detector_io import (CONFIG, KAIST, config, dataset, detector, digest, hits70, prediction,
                         prepare_batch_inputs, seed_all, start_end_collate, write_json, write_lines)
from train_detector import select, train_item, save_atomic, rng_state, restore_rng
from training_speed import enable_cache, enable_batched_boundary
from o23 import npz_length, batch_shape, pad_inputs, native_head_masks

CHECKPOINT = KAIST/"checkpoints/system3_seed2023.pth"
VAL_F1 = ROOT/"runs/native/O23/2023/v1/val_wav_cuda171"
LABELS = ROOT/"manifests/official_35fcbaf"
COUNTS = {"S10Native":10,"S20Native":20}


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def expand(native,count):
    old = native.query_embed.weight.detach()
    assert old.shape==(10,2)
    if count==20:
        added=old.clone()
        added[:,0]=torch.logit((torch.arange(10,device=old.device,dtype=old.dtype)+.5)/10)
        native.query_embed=nn.Embedding.from_pretrained(torch.cat((old,added)),freeze=False)
        native.num_queries=20
    w=native.query_embed.weight.detach()
    assert torch.equal(w[:10],old) and len(torch.unique(w,dim=0))==count
    return w.cpu().tolist()


class NativeValidation:
    def __init__(self,opt,ids):
        self.truth={m["qid"]:m for m in read_rows(LABELS/"castella_val_release.jsonl")}
        self.ids=ids
        self.keep=set(ids)
        val=dataset(opt,"val")
        enable_cache(val)
        original=json.loads((VAL_F1/"manifest.json").read_bytes())
        if digest(opt.val_path)!=original["split_sha256"] or digest(VAL_F1/"features.json")!=original["feature_hashes_sha256"]:
            raise ValueError("Original native validation inputs changed")
        hashes=json.loads((VAL_F1/"features.json").read_bytes())
        self.released={r["qid"]:r for r in read_rows(VAL_F1/"val_preds.jsonl")}
        self.released_raw={r["qid"]:r for r in read_rows(VAL_F1/"continuous.jsonl")}
        lengths={}
        def length(group,path,key):
            tag=group+"/"+path.name
            if tag not in hashes:
                return None
            if tag not in lengths:
                if digest(path)!=hashes[tag]:
                    raise ValueError(tag)
                lengths[tag]=npz_length(path,key)
            return lengths[tag]
        self.batches=[]
        for offset in range(0,len(val),opt.eval_bsz):
            group=[]
            indices=[]
            for i,m in enumerate(val.data[offset:offset+opt.eval_bsz],offset):
                a=length("audio_1hz",Path(opt.a_feat_dir)/(m["vid"]+".npz"),"features")
                t=length("text",Path(opt.t_feat_dir)/("qid"+m["qid"]+".npz"),"last_hidden_state")
                group.append(dict(audio=min(a,opt.max_a_l) if a else None,text=t,duration=m["duration"]))
                if m["qid"] in self.released:
                    assert a and t
                    indices.append(i)
            audio,text,verified_a,verified_t=batch_shape(group,opt)
            b=original["batches"][len(self.batches)]
            assert (audio,text,len(indices),verified_a,verified_t)==(b["audio"],b["text"],b["used"],b["audio_verified"],b["text_verified"])
            for i in indices:
                m=val.data[i]
                truth=self.truth[m["qid"]]
                assert all(m[k]==truth[k] for k in ("qid","vid","query","duration"))
            meta,collated=start_end_collate([val[i] for i in indices])
            inputs,_=prepare_batch_inputs(collated,"cuda")
            pad_inputs(inputs,audio,text)
            self.batches.append((meta,inputs,group,indices,offset,audio,text))

    @torch.inference_mode()
    def run(self,model,dest,slots,zero=False):
        dest.mkdir(exist_ok=True)
        model.eval()
        first,full,raw=[],[],[]
        zero_errors=[]
        for meta,inputs,group,indices,offset,audio,text in self.batches:
            hooks=[] if len(indices)==len(group) else native_head_masks(model,group,indices,offset,audio,text,"cuda")
            try:
                out=model(**inputs)
            finally:
                for hook in hooks:
                    hook.remove()
            scores=out["pred_logits"].softmax(-1)[...,0].cpu()
            final=out["pred_spans"].cpu()
            assert scores.shape==(len(meta),slots) and final.shape==(len(meta),slots,2)
            assert torch.isfinite(scores).all() and torch.isfinite(final).all()
            for m,cw,p in zip(meta,final,scores):
                if m["qid"] not in self.keep:
                    continue
                order=p.argsort(descending=True,stable=True)
                row,continuous=prediction(m,cw,p,order,300)
                if zero and slots==10:
                    ref=self.released[m["qid"]]
                    old=self.released_raw[m["qid"]]
                    actual=np.asarray(continuous); recorded=np.asarray(old["refined"])
                    zero_errors.append(dict(qid=m["qid"],exact=row==ref,
                        ranks_equal=order.tolist()==old["rank_to_slot"],
                        coords_equal=[v[:2] for v in row["pred_relevant_windows"]]==[v[:2] for v in ref["pred_relevant_windows"]],
                        max_abs_raw_p=float(np.max(abs(actual[:,2]-recorded[:,2]))),
                        max_abs_seconds=float(np.max(abs(actual[:,:2]-recorded[:,:2]))),
                        max_abs_export_p=float(np.max(abs(np.asarray(row["pred_relevant_windows"])[:,2]-np.asarray(ref["pred_relevant_windows"])[:,2])))))
                # Ranking precedes score rounding, exactly as in the released export.
                full.append(dict(**row,rank_to_slot=order.tolist()))
                first.append(dict(row,pred_relevant_windows=row["pred_relevant_windows"][:10],rank_to_slot=order[:10].tolist()))
                raw.append(dict(qid=m["qid"],vid=m["vid"],duration=m["duration"],rank_to_slot=order.tolist(),
                                cxw_by_slot=cw.tolist(),foreground_by_slot=p.tolist(),pred_relevant_windows=continuous))
        assert [r["qid"] for r in first]==self.ids
        write_lines(dest/"val_preds.jsonl",first)
        write_lines(dest/"all_slots.jsonl",full)
        write_lines(dest/"continuous.jsonl",raw)
        scores=np.sum([hits70(r,self.truth[r["qid"]]) for r in first],axis=0)
        all_hit=sum(hits70(r,self.truth[r["qid"]])[1] for r in full)
        assert all_hit>=scores[1]
        if zero and slots==10:
            write_lines(dest/"numerical_replay.jsonl",zero_errors)
            if not all(z["ranks_equal"] and z["coords_equal"] and z["max_abs_raw_p"]<=2e-4 and
                       z["max_abs_export_p"]<=.000100001 and z["max_abs_seconds"]<=.01 for z in zero_errors):
                raise ValueError("Zero-update native replay failed; see epoch_000/numerical_replay.jsonl")
            assert scores.tolist()==[108,199]
        return dict(n=len(first),r1_hits=int(scores[0]),oracle10_hits=int(scores[1]),oracle_all_hits=int(all_hit),
                    tail_only=int(all_hit-scores[1]),R1_at_07=100*float(scores[0])/len(first))


def main(name,until=200):
    count=COUNTS[name]
    out=RUN/name
    out.mkdir(exist_ok=True)
    seed_all(2023)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(3)
    assert "4080 SUPER" in torch.cuda.get_device_name()
    opt=config(CONFIG/"B200_fixed.yml","cuda")
    native_opt=config(CONFIG/"O23.yml","cuda")
    qids={s:(COHORT/(s+".txt")).read_text().splitlines() for s in ("train","val")}
    train=dataset(opt,"train",labels=True)
    verified={}
    total=select(train,"G1",COHORT/"train.txt",True,ROOT/"manifests/m2d2025_f32_v1/castella",verified,{}, {})
    assert [m["qid"] for m in train.data]==qids["train"] and len(train)==1100 and total==2182
    enable_cache(train)
    with torch.inference_mode():
        val=NativeValidation(native_opt,qids["val"])
        evaluator,_=detector(native_opt,CHECKPOINT)
        evaluator_initial=expand(evaluator,count)
    model,crit=detector(opt,CHECKPOINT)
    initial=expand(model,count)
    assert evaluator_initial==initial
    released=torch.load(CHECKPOINT,map_location="cpu",weights_only=True)["model"]
    for k,t in model.state_dict().items():
        assert torch.equal((t[:10] if k=="query_embed.weight" else t).cpu(),released[k])
    from cuda_scan import install as use_fast_scan
    from accelerated_ops import install as accelerate
    use_fast_scan(model)
    accelerate(model,crit)
    enable_batched_boundary(crit,1)
    # The evaluator retains the archived native scan and original padded batch grouping.
    files={str(k):v for k,v in sorted(verified.items())}
    cfg=dict(arm=name,slots=count,qids=qids,seed=2023,epochs=200,batch=32,precision="FP32",tf32=False,
             parent_sha=digest(CHECKPOINT),parent=str(CHECKPOINT),initial_refpoint_logits=initial,
             new_points="center=(index+0.5)/10; same-slot original width logit; first 10 untouched",
             train_config_sha=digest(CONFIG/"B200_fixed.yml"),val_config_sha=digest(CONFIG/"O23.yml"),
             native_validation_receipt=digest(VAL_F1/"manifest.json"),native_training=True,steps_per_epoch=35,
             train_features_sha=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
             split_sha={s:digest(LABELS/f"castella_{s}_release.jsonl") for s in qids},
             code_sha=digest(__file__),params=sum(p.numel() for p in model.parameters()))
    if (out/"config.json").is_file():
        old=json.loads((out/"config.json").read_bytes())
        if cfg!=old:
            if ((out/"last.pth").is_file() or (out/"epoch_001").exists() or
                dict(old,code_sha=cfg["code_sha"])!=cfg):
                raise ValueError("Slot run protocol changed")
            write_json(out/"config_before_zero_replay_fix.json",old)
    write_json(out/"config.json",cfg)
    write_json(out/"features.json",files)
    if not (out/"epoch_000/metrics.json").is_file():
        write_json(out/"epoch_000/metrics.json",val.run(evaluator,out/"epoch_000",count,zero=True))
    optimizer=torch.optim.AdamW(model.parameters(),lr=opt.lr,weight_decay=opt.wd)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,opt.lr_drop)
    e,pos,best,best_e=1,0,-1,0
    elapsed,loss_sum=0.,0.
    if (out/"last.pth").is_file():
        ck=torch.load(out/"last.pth",map_location="cpu",weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["scheduler"])
        restore_rng(ck["rng"])
        e,pos,best,best_e,elapsed,loss_sum=[ck[k] for k in ("epoch","next","best","best_epoch","seconds","loss_sum")]
    def save(epoch,next_pos,seconds,loss):
        save_atomic(out,"last.pth",dict(epoch=epoch,next=next_pos,seconds=seconds,loss_sum=loss,best=best,best_epoch=best_e,
                    model=model.state_dict(),opt=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state()))
        write_json(out/"progress.json",dict(completed_epochs=epoch-1,next=next_pos))
    for epoch in range(e,until+1):
        tic=time.monotonic()
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(2023+epoch-1)).tolist()
        model.train()
        crit.train()
        for i in range(pos,len(train),32):
            ids=order[i:i+32]
            _,data=start_end_collate([train_item(train,j,True) for j in ids])
            inputs,targets=prepare_batch_inputs(data,"cuda")
            result=model(**inputs,targets=targets)
            assert result["pred_spans"].shape[1]==result["pred_spans_cascade"].shape[1]==result["coarse_outputs"]["pred_spans"].shape[1]==count
            assert all(v["pred_logits"].shape[1]==count for v in result["aux_outputs"])
            k=opt.dn_num_groups*max(len(x["spans"]) for x in targets["span_labels"])
            assert result["dn_pred_logits"].shape[:2]==result["dn_valid"].shape==(len(ids),k)
            if epoch==1 and i==0:
                # Structural audit uses a restored RNG to avoid changing the next stochastic draw.
                state=rng_state()
                _,_,_,mask=model._build_dn_queries(targets["span_labels"],len(ids),"cuda")
                restore_rng(state)
                assert mask.shape==(count+k,count+k) and mask[:count,count:].all() and mask[count:,:count].all()
                assert not mask[:count,:count].any()
                write_json(out/"slot_audit.json",dict(main=count,denoising=k,mask_shape=list(mask.shape),coarse=count,
                           cascade=count,auxiliary=count,shared_weights_equal=True))
            loss_dict=crit(result,targets)
            loss=sum(loss_dict[k]*w for k,w in crit.weight_dict.items() if k in loss_dict)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),opt.grad_clip,error_if_nonfinite=True)
            optimizer.step()
            loss_sum+=float(loss.detach())*len(ids)
            if STOP.is_file() and i+len(ids)<len(train):
                save(epoch,i+len(ids),elapsed+time.monotonic()-tic,loss_sum)
                return
        scheduler.step()
        with torch.inference_mode():
            evaluator.load_state_dict(model.state_dict())
        folder=out/f"epoch_{epoch:03d}"
        m=val.run(evaluator,folder,count)
        m.update(epoch=epoch,steps=35,train_loss=loss_sum/len(train),seconds=elapsed+time.monotonic()-tic)
        write_json(folder/"metrics.json",m)
        if m["r1_hits"]>best:
            best,best_e=m["r1_hits"],epoch
            save_atomic(out,"best.pth",dict(epoch=epoch,hits=best,model=model.state_dict()))
        if epoch in (40,200):
            ckpath=out/f"best_first{epoch}.pth"
            shutil.copyfile(out/"best.pth",ckpath)
            sel=out/f"epoch_{best_e:03d}"
            write_json(out/f"calibration_{epoch}.json",dict(horizon=epoch,best_epoch=best_e,best_hits=best,
                       n=len(qids["val"]),model=str(ckpath),model_sha256=digest(ckpath),current=m,
                       best_predictions=str(sel/"val_preds.jsonl"),best_all=str(sel/"all_slots.jsonl"),
                       predictions_sha256=digest(sel/"val_preds.jsonl"),current_predictions=str(folder/"val_preds.jsonl")))
        pos,elapsed,loss_sum=0,0.,0.
        save(epoch+1,0,0.,0.)
        print(json.dumps(m),flush=True)
        if STOP.is_file():
            return


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("arm",choices=COUNTS)
    p.add_argument("--until",type=int,choices=(2,200),default=200)
    args=p.parse_args()
    main(args.arm,args.until)

