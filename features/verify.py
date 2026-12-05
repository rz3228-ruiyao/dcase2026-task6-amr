"""Independently replay stored pilot rows on CPU using the KAIST entry points."""
import argparse
import json
from pathlib import Path
import sys

from extract import BERT, CHECKPOINT, PORTABLE, RECIPE, ROOT, SR, dense_raw, text_model
import librosa
import numpy as np
import torch
from portable_m2d import PortableM2D

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"upstream/kaist/tools"))
from extract_m2d_features import sliding_windows, encode_windows


def compare(a,b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError((a.shape,b.shape))
    flat_a,flat_b = a.reshape(-1,768),b.reshape(-1,768)
    cos = np.sum(flat_a*flat_b,axis=1)/(np.linalg.norm(flat_a,axis=1)*np.linalg.norm(flat_b,axis=1))
    return dict(max_abs=float(np.abs(a-b).max()),min_cos=float(cos.min()),
                passes=bool(np.allclose(a,b,atol=1e-4,rtol=1e-4) and cos.min()>=.99999))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vid",default="rwb6PSAee5Y")
    ap.add_argument("--anchors-only",action="store_true")
    opt = ap.parse_args()
    torch.set_num_threads(4)
    base = ROOT/"assets/castella"/RECIPE
    wav = ROOT/"raw/castella/val"/(opt.vid+".wav")
    rows = [json.loads(line) for line in (ROOT/"manifests/official_35fcbaf/castella_val_release.jsonl").read_text().splitlines()]
    duration = next(r["duration"] for r in rows if r["vid"]==opt.vid)
    srcref = PortableM2D(str(CHECKPOINT),flat_features=True).cpu().eval()
    sparse = sliding_windows(str(wav))
    anchor = np.load(base/"audio_1hz"/(opt.vid+".npz"))["features"]
    ix = [0,len(sparse)//2,len(sparse)-1]
    scores = {"anchors":compare(encode_windows(srcref,sparse[ix],"cpu"),anchor[ix])}
    if not opt.anchors_only:
        y,_ = librosa.load(wav,sr=SR,mono=True)
        y = y[:duration*SR]
        t = len(y)//SR
        mid = np.load(base/"audio_2hz_odd"/(opt.vid+".npz"))["features"]
        wide = np.load(base/"audio_2s_1hz"/(opt.vid+".npz"))["features"]
        j = t//2
        midpoint = y[(j*SR+SR//2):(j*SR+3*SR//2)]
        scores["midpoint"] = compare(encode_windows(srcref,torch.from_numpy(midpoint[None]),"cpu"),mid[j:j+1])
        edge_waves = []
        for center in (SR//2,(t-1)*SR+SR//2):
            left = center-SR
            right = center+SR
            edge_waves.append(np.pad(y[max(left,0):min(right,len(y))],(max(-left,0),max(right-len(y),0))))
        scores["wide"] = compare(encode_windows(srcref,torch.from_numpy(np.stack(edge_waves)),"cpu"),wide[[0,-1]])
        real,interp=dense_raw(anchor,t,mid),dense_raw(anchor,t)
        assert np.array_equal(real[::2],interp[::2])
        assert np.array_equal(interp[1::2],.5*(anchor[:t-1]+anchor[1:t]))
        scores["true_vs_interp_midpoint_mae"]=float(np.abs(real[1::2]-interp[1::2]).mean())
    del srcref
    tok,bert=text_model("cpu")
    for r in rows[:4]:
        inp=tok([r["query"]],padding="longest",truncation=True,max_length=32,return_tensors="pt")
        v=bert(input_ids=inp.input_ids,attention_mask=inp.attention_mask).last_hidden_state[0].numpy()
        scores[r["qid"]]=compare(v,np.load(base/"text"/f"qid{r['qid']}.npz")["last_hidden_state"])
    print(json.dumps(scores,indent=2))
    if any(not v["passes"] for v in scores.values() if isinstance(v,dict)):
        raise SystemExit(1)


if __name__=="__main__":
    main()
