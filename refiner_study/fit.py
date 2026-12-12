"""Local adapters for teammate's dual-scale implementation. No access to test labels."""
from study import *
import numpy as np, torch, random
from torch.nn import functional as F
import train_and_eval as ref
from common import hit

def project_text(items):
    w=torch.load(KA,map_location='cpu',weights_only=True)['model']
    xs=[]
    for it in items:
        with np.load(A/'m2d2025_f32_v1/text'/('qid'+it['qid']+'.npz')) as f:
            x=torch.from_numpy(f['last_hidden_state'].astype(np.float32))
        assert torch.equal(x.half(),it['text']) and len(x)>0
        xs.append(x)
    a=torch.cat(xs)
    for i in range(2):
        k='input_txt_proj.'+str(i)+'.'
        a=F.layer_norm(a,(a.shape[-1],),w[k+'LayerNorm.weight'],w[k+'LayerNorm.bias'])
        a=F.linear(a,w[k+'net.1.weight'],w[k+'net.1.bias'])
        if i==0: a=a.relu()
    assert a.shape[-1]==256 and torch.isfinite(a).all()
    return list(a.split([len(x) for x in xs]))

def make_data(coarse):
    data={s:load(s) for s in SIZES}
    assert not {r['vid'] for r in data['train']} & {r['vid'] for r in data['val']}
    g=g_order(data['val'])
    val=data['val']
    assert sum(hit(x['boxes'][o[0][0]],x['windows']) for x,o in zip(val,g))==118
    assert sum(any(hit(x['boxes'][j],x['windows']) for j,_ in o) for x,o in zip(val,g))==231
    items=data['train']+val
    text=project_text(items)
    rows=ref.prepare_rows(items)
    ids={x['vid']:int(x['duration']) for x in rows}
    assert len(ids)==996 and all(ids[x['vid']]==x['duration'] for x in rows)
    index={v:i for i,v in enumerate(ids)}
    tt=max(ids.values())*7
    bank=torch.zeros((len(ids),tt,768),device='cuda',dtype=torch.float16)
    hashes={}
    for i,(v,dur) in enumerate(ids.items()):
        if i%200==0:
            healthy()
            event('features',loaded=i,total=len(ids),coarse=coarse)
        p=A/('m2d2025_f32_v1/audio_1hz' if coarse else 'fine160/even')/(v+'.npz')
        hashes[v]=digest(p)
        with np.load(p) as f:
            t=f['features' if coarse else 'tokens']
            if coarse: t=np.repeat(t[:dur,None,:],7,axis=1)
            assert t.shape[0]>=dur and t.shape[1:]==(7,768) and np.isfinite(t[:dur]).all(),(v,dur,t.shape)
            bank[i,:dur*7].copy_(torch.from_numpy(t[:dur].reshape(-1,768)))
    tok=torch.arange(tt)
    centers=(tok//7+torch.minimum((tok%7+.5)*.16,torch.tensor(.98))).cuda()
    lens=[len(x['boxes']) for x in rows]
    tlens=[len(x) for x in text]
    def pad(xs,padval=0):
        return torch.nn.utils.rnn.pad_sequence(xs,batch_first=True,padding_value=padval).cuda()
    src,box,gold,ov=[pad([x[key] for x in rows]) for key in ('source','base_xx','tgt_xx','best_iou')]
    tx=pad(text)
    txtpad=(torch.arange(max(tlens))[None,:]>=torch.tensor(tlens)[:,None]).cuda()
    cmask=(torch.arange(max(lens))[None,:]<torch.tensor(lens)[:,None]).cuda()
    dur=torch.tensor([x['duration'] for x in rows],device='cuda',dtype=torch.float32)
    idx=torch.tensor([index[x['vid']] for x in rows],device='cuda')
    assert torch.equal(cmask,(src>=0)&cmask)
    def batch(order):
        ix=torch.tensor(order,device='cuda')
        d=dur[ix]
        n=max(lens[j] for j in order)
        l=max(tlens[j] for j in order)
        t=max(ids[rows[j]['vid']] for j in order)*7
        ft=centers[:t].expand(len(order),-1)
        fp=ft>=d[:,None]
        inputs=(src[ix,:n],box[ix,:n],d,tx[ix,:l],txtpad[ix,:l],bank[:,:t][idx[ix]].float(),ft,fp)
        return inputs,(gold[ix,:n],ov[ix,:n],cmask[ix,:n])
    manifest={'audio':hashes,'text':hashlib.sha256(torch.cat(text).numpy().tobytes()).hexdigest(),
              'qids':[x['qid'] for x in rows]}
    m=OUT/('coarse.json' if coarse else 'fine.json')
    if m.exists(): assert read(m)==manifest
    else: write(m,manifest)
    return rows,batch,g

def model_for(arm):
    model=ref.MinimalDualScaleRefiner().cuda()
    assert sum(p.numel() for p in model.parameters())==577285
    if arm in ('D2','D3','D4'):
        keep={'D2':[1,1,1,0,0,0],'D3':[0,0,0,1,1,1],'D4':[1,1,0,1,1,0]}[arm]
        mask=torch.tensor(keep,device='cuda').repeat_interleave(128)
        model.boundary_proj.register_forward_pre_hook(lambda m,x:(x[0]*mask.to(x[0].dtype),))
    if arm=='D5':
        model.cross_attn.register_forward_hook(lambda m,a,out:(out[0]*0,out[1]))
    return model

def loss_fn(arm,logits,legal,inputs,target,shifts):
    # Same masks and reduction as compute_loss; avoid -inf * 0 on empty masks.
    bx,dur=inputs[1:3]
    gt,ov,cmask=target
    pos=(ov>=.4)&cmask
    z=logits.float()
    y=(gt-bx).round().long()+2
    valid=(y>=0)&(y<5)&pos.unsqueeze(-1)&legal.gather(-1,y.clamp(0,4).unsqueeze(-1)).squeeze(-1)
    ce=F.cross_entropy(z.flatten(0,2),y.masked_fill(~valid,-100).flatten(),reduction='sum')/valid.sum().clamp_min(1)
    if arm=='D8': return ce
    delta=(z.softmax(-1)*shifts).sum(-1)
    s,e=(bx+delta).unbind(-1)
    e=torch.minimum(e,dur[:,None])
    s=torch.minimum(s.clamp_min(0),e)
    pred=torch.stack((s,e),-1)/dur[:,None,None]
    gold=gt/dur[:,None,None]
    a,b=pred.unbind(-1)
    c,d=gold.unbind(-1)
    inter=(torch.minimum(b,d)-torch.maximum(a,c)).clamp_min(0)
    union=(b-a)+(d-c)-inter
    outer=(torch.maximum(b,d)-torch.minimum(a,c)).clamp_min(0)
    giou=inter/union.clamp_min(1e-9)-(outer-union)/outer.clamp_min(1e-9)
    l1=(ref.span_xx_to_cxw(pred)-ref.span_xx_to_cxw(gold)).abs().mean(-1)
    reg=((1-giou+5*l1)*pos).sum()/pos.sum().clamp_min(1)
    return reg if arm=='D7' else ce+reg

@torch.inference_mode()
def predict(model,rows,batch,start,end):
    model.eval()
    pr=[]
    for j in range(start,end,16):
        r=range(j,min(j+16,end))
        inp,_=batch(r)
        with torch.autocast('cuda',dtype=torch.bfloat16): z,_=model(*inp)
        p=z.float().softmax(dim=-1).cpu().numpy()
        assert np.isfinite(p).all()
        pr.extend(p[i,:len(rows[k]['boxes'])] for i,k in enumerate(r))
    return ref.decode_soft_boxes(rows[start:end],pr)

def fit(arm,seed,data):
    path=OUT/'models'/f'{arm}_s{seed}'
    path.mkdir(exist_ok=True,parents=True)
    rows,batch,g=data
    n=SIZES['train']
    val=rows[n:]
    ref.set_seed(seed)
    model=model_for(arm)
    rng=random.Random(seed)
    init=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    if arm!='D1': assert init==read(OUT/'models'/f'D1_s{seed}'/'done.json')['init']
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-3)
    history=[]
    best=-1
    start=time.perf_counter()
    event('fit_start',arm=arm,seed=seed)
    for ep in range(1,16):
        healthy()
        order=list(range(n))
        rng.shuffle(order)
        model.train()
        opt.zero_grad(set_to_none=True)
        sums=torch.zeros((),device='cuda')
        for i in range(0,n,8):
            inputs,tgt=batch(order[i:i+8])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,legal=model(*inputs)
            loss=loss_fn(arm,logits,legal,inputs,tgt,model.shifts)
            if i==0 and ep==1 and arm=='D1':
                with torch.no_grad():
                    ref_loss,_=ref.compute_loss(logits,legal,inputs[1],tgt[0],inputs[2],tgt[2],tgt[1],model.shifts)
                    torch.testing.assert_close(loss,ref_loss,rtol=1e-5,atol=1e-6)
            (loss/2).backward()
            sums+=loss.detach()
            if (i//8)%2 or i+8>=n:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
        boxes,stats=predict(model,rows,batch,n,len(rows))
        first=sum(hit(b[o[0][0]],r['windows']) for b,o,r in zip(boxes,g,val))
        rec=dict(epoch=ep,first=first,loss=float(sums)/((n+7)//8),seconds=round(time.perf_counter()-start,2))
        history.append(rec)
        if first>best:
            best,epoch,chosen=first,ep,boxes
            torch.save(model.state_dict(),path/'best.tmp')
            (path/'best.tmp').replace(path/'best.pth')
        write(path/'curve.json',history)
        event('epoch',arm=arm,seed=seed,**rec)
    model.load_state_dict(torch.load(path/'best.pth',weights_only=True))
    replay,stats=predict(model,rows,batch,n,len(rows))
    assert replay==chosen
    def save(sp,rs,bxs):
        f=path/(sp+'.json')
        write(f,{r['qid']:b for r,b in zip(rs,bxs)})
        return digest(f)
    files={'best.pth':digest(path/'best.pth'),'val.json':save('val',val,chosen)}
    if arm=='D1':
        train_boxes,_=predict(model,rows,batch,0,n)
        files['train.json']=save('train',rows[:n],train_boxes)
    rec=dict(arm=arm,seed=seed,epoch=epoch,first=best,seconds=round(time.perf_counter()-start,2))
    write(path/'done.json',dict(**rec,init=init,files=files,stats=stats,plan=digest(OUT/'plan.json')))
    event('fit_complete',**rec)

def run(arms):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    data=None
    for arm in arms:
        for seed in SEEDS:
            healthy()
            p=OUT/'models'/f'{arm}_s{seed}'
            if (p/'done.json').exists():
                s=read(p/'done.json')
                assert s['plan']==digest(OUT/'plan.json') and all(digest(p/k)==v for k,v in s['files'].items())
                continue
            if data is None or coarse!=(arm=='D6'):
                data=None
                torch.cuda.empty_cache()
                coarse=arm=='D6'
                data=make_data(coarse)
            fit(arm,seed,data)
        event('arm_complete',arm=arm,count=len(SEEDS))
