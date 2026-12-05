"""Extract frozen features locally; see 分工/特征执行.md for invocation."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile

from prepare import BERT, CHECKPOINT, PORTABLE, RECEIPT, ROOT, sha

sys.path.insert(0, str(ROOT / "envs/m2d_extra"))
sys.path.insert(0, str(PORTABLE.parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "cache/numba"))
import librosa
import numpy as np
import torch
from timeline import tail_evidence
from transformers import BertConfig, BertModel, BertTokenizerFast

SR = 16000
RECIPE = "m2d2025_f32_v1"
GROUP = {"anchors": "audio_1hz", "odd": "audio_2hz_odd", "wide": "audio_2s_1hz"}


def dense_raw(anchors, t, odd=None):
    if not 1 <= t <= len(anchors) or (odd is not None and odd.shape != (t - 1, 768)):
        raise ValueError("incompatible anchor/midpoint lengths")
    a = anchors[:t]
    result = np.empty((2*t-1, 768), np.float32)
    result[::2] = a
    result[1::2] = (a[:-1]+a[1:])*np.float32(.5) if odd is None else odd
    return result


def time_cells(centers, duration):
    edges = np.r_[0, (centers[:-1]+centers[1:])//2, round(duration*SR)] / SR
    return np.column_stack([edges[:-1], edges[1:]]).astype(np.float32) / np.float32(duration)


def encode_at(model, y, c, width, batch, device):
    out = np.empty((len(c), 768), np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(y, width//2), width)
    for j in range(0, len(c), batch):
        x = torch.from_numpy(windows[c[j:j+batch]].copy()).to(device)
        out[j:j+len(x)] = model.encode_clap_audio(x).float().cpu().numpy()
    return out


def publish(path, value, key):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            if key:
                if value.dtype != np.float32 or value.ndim != 2 or value.shape[1] != 768 or not np.isfinite(value).all():
                    raise ValueError("invalid features")
                np.savez(tmp, **{key: value})
            else:
                tmp.write(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())
        finally:
            tmp.close()
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def safe_id(key):
    if not key or key in (".", "..") or any(c in key for c in '/\\:<>"|?*') or key.endswith((".", " ")):
        raise ValueError(f"invalid ID {key!r}")
    return key


class Cache:
    def __init__(self, corpus, device):
        self.base = ROOT / "assets" / corpus / RECIPE
        self.receipts = ROOT / "manifests" / RECIPE / corpus
        self.signature = {"weights": sha(RECEIPT), "code": sha(Path(__file__)), "device":device}

    def paths(self, group, key):
        safe_id(key)
        return self.base/group/f"{key}.npz", self.receipts/group/f"{key}.json"

    def ready(self, group, key, metadata):
        path, receipt = self.paths(group,key)
        if not receipt.exists():
            if path.exists():
                raise ValueError(f"unverified cache file {path}")
            return False
        record = json.loads(receipt.read_text(encoding="utf8"))
        signature = dict(record["recipe"])
        # Initial pilot used the same audio code, before the text-only loading fix.
        compatible = {"f27107dd98fd6bbec38e31228f3bea53b1d139e403e69713d6b35434b92647c5",
                      "91157a70aadb3c5ab1834b4ca321531cd3bb7e75457ed32f82a000a4a04a70d6",
                      "84a22e3fa8d58b329eecd4c1a35a25c78b120c85e99007f6267a77f36808c026"}
        if group in GROUP.values():
            compatible.add("406660386a6c9d60777c5918078a876d4a594dbd8def46585ee2075cc212598d")
        if signature["code"] in compatible:
            signature["code"] = self.signature["code"]
        # Both backends produce FP32. Keep the originating backend in the receipt.
        if signature["device"] in ("cpu","cuda"):
            signature["device"] = self.signature["device"]
        if record["source"] != metadata or signature != self.signature:
            raise ValueError(f"cache identity conflict {path}")
        if not path.exists() or sha(path) != record["sha256"]:
            raise ValueError(f"corrupt cache {path}")
        return True

    def write(self, group, key, metadata, array):
        path, receipt = self.paths(group,key)
        publish(path,array,"last_hidden_state" if group=="text" else "features")
        publish(receipt,{"source":metadata,"recipe":self.signature,"shape":list(array.shape),
                         "dtype":"float32","sha256":sha(path)},None)


def text_model(device):
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    state = checkpoint.get("model",checkpoint)
    prefix = "text_encoder.text_encoder."
    weights = {k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
    model = BertModel(BertConfig.from_pretrained(BERT, local_files_only=True))
    model.load_state_dict(weights, strict=True)
    return BertTokenizerFast.from_pretrained(BERT, local_files_only=True), model.to(device).eval()


def text_job(rows, cache, opt):
    tokenizer, model = text_model(opt.device)
    pending = []
    hits = 0
    for key, row in rows.items():
        meta = {"query": row["query"], "vid": row["vid"]}
        if cache.ready("text","qid"+key,meta):
            hits += 1
        else:
            pending.append((key,meta))
    for start in range(0,len(pending),opt.batch):
        samples = pending[start:start+opt.batch]
        enc = tokenizer([m["query"] for _,m in samples], padding=True,truncation=True,
                        max_length=32,return_tensors="pt").to(opt.device)
        h = model(input_ids=enc.input_ids,attention_mask=enc.attention_mask).last_hidden_state
        for (key,m), value, length in zip(samples,h,enc.attention_mask.sum(1).tolist()):
            cache.write("text","qid"+key,m,value[:length].float().cpu().numpy())
        if start % (opt.batch*32)==0:
            print("text",start+len(samples),"/",len(pending),flush=True)
    print(json.dumps({"text_written":len(pending),"verified_hits":hits}),flush=True)


def sources(paths, vids):
    for path in paths:
        if path.suffix.lower()==".tar":
            with tarfile.open(path) as tar:
                members = {m.name:m for m in tar if m.isfile()}
                for name in sorted(members):
                    if not name.endswith(".json"):
                        continue
                    bg = Path(json.load(tar.extractfile(members[name]))["bg"]["path"])
                    vid = bg.parent.name+"_"+bg.stem
                    if vid in vids:
                        wav = name[:-5]+".wav"
                        yield vid,tar.extractfile(members[wav]).read(),str(path)+"!"+wav
        else:
            files = sorted(path.rglob("*.wav")) if path.is_dir() else [path]
            for f in files:
                if f.stem in vids:
                    yield f.stem,f.read_bytes(),str(f)


def audio_job(rows, cache, opt):
    from portable_m2d import PortableM2D
    model = PortableM2D(str(CHECKPOINT), flat_features=True).to(opt.device).eval()
    vids = {}
    for row in rows.values():
        if vids.setdefault(row["vid"],row["duration"]) != row["duration"]:
            raise ValueError("inconsistent annotation duration")
    done = set()
    for vid,raw,location in sources(opt.audio,vids):
        dur = vids[vid]
        y,_ = librosa.load(io.BytesIO(raw),sr=SR,mono=True)
        n = len(y)
        if n == 0 or not 0 < dur <= 300:
            print("unusable length",vid,n,dur,flush=True)
            continue
        review = abs(n/SR-dur)>=1 or n<SR
        digest = hashlib.sha256(raw).hexdigest()
        audit = None
        if review:
            print("review length; retain official anchors",vid,n,dur,flush=True)
        source = y[:int(SR*dur)]
        t = len(source)//SR
        original = (2*np.arange(n//SR)+1)*(SR//2)
        common = original[:t]
        groups = {"anchors":(y,original,SR),"odd":(source,common[:-1]+SR//2,SR),
                  "wide":(source,common,2*SR)}
        for name in opt.groups:
            if review and name != "anchors":
                if opt.corpus != "castella" or not 1 <= n/SR-dur <= 1.05:
                    continue
                if audit is None:
                    anchor, receipt = cache.paths(GROUP["anchors"], vid)
                    if not receipt.exists():
                        raise ValueError(f"tail audit requires extracted anchors for {vid}")
                    record = json.loads(receipt.read_text(encoding="utf8"))
                    if (record["source"]["raw_sha256"] != digest
                            or record["sha256"] != sha(anchor)):
                        raise ValueError(f"source mismatch in tail audit for {vid}")
                    audit = tail_evidence(vid,location,digest,dur,n,anchor)
                    publish(cache.receipts/"timeline"/(vid+".json"),audit,None)
                    print("tail audit",vid,audit["accepted"],flush=True)
                if not audit["accepted"]:
                    continue
            wave,centers,width = groups[name]
            meta = {"vid":vid,"raw_sha256":digest,"N":n,"U":len(source),
                    "T":t,"D":dur,"width":width,"centers":centers.tolist(),
                    "left_pad":np.maximum(0,width//2-centers).tolist(),
                    "right_pad":np.maximum(0,centers+width//2-len(wave)).tolist()}
            if audit is not None and name != "anchors":
                meta["tail_audit_sha256"] = sha(cache.receipts/"timeline"/(vid+".json"))
            if n < SR:
                if n <= 200:
                    print("too short for reflect padding",vid,n,flush=True)
                    continue
                meta.update(centers=[n / 2], width=n,left_pad=[0],right_pad=[0])
            if not cache.ready(GROUP[name],vid,meta):
                if n < SR:
                    values = model.encode_clap_audio(torch.from_numpy(y[None]).to(opt.device)).cpu().float().numpy()
                else:
                    values = encode_at(model,wave,centers,width,opt.batch,opt.device)
                cache.write(GROUP[name],vid,meta,values)
        done.add(vid)
        print("audio",vid,n,t,location,flush=True)
        if opt.limit and len(done)>=opt.limit:
            break
    print(json.dumps({"processed_vids":len(done),"annotation_vids":len(vids)}),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["text","audio"])
    ap.add_argument("corpus",choices=["castella","clotho-moment","dcase2026_eval"])
    ap.add_argument("--jsonl",type=Path,nargs="+",required=True)
    ap.add_argument("--audio",type=Path,nargs="+")
    ap.add_argument("--groups",choices=list(GROUP),nargs="+",default=list(GROUP))
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--batch",type=int,default=16)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--limit",type=int)
    opt = ap.parse_args()
    if opt.batch < 1 or opt.threads < 1 or (opt.mode=="audio" and not opt.audio):
        ap.error("positive batch/threads and audio paths for audio mode are required")
    torch.set_num_threads(opt.threads)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cache = Cache(opt.corpus,opt.device)
    rows = {}
    for path in opt.jsonl:
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            qid = str(row["qid"])
            prev = rows.setdefault(qid,row)
            if (prev["query"],prev["vid"]) != (row["query"],row["vid"]):
                raise ValueError(f"conflicting qid {qid}")
    if opt.mode=="text" and opt.limit:
        rows = dict(list(rows.items())[:opt.limit])
    with torch.inference_mode():
        if opt.mode=="text":
            text_job(rows,cache,opt)
        else:
            audio_job(rows,cache,opt)


if __name__=="__main__":
    main()
