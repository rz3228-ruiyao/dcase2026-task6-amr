"""One locked CASTELLA development-testing comparison of previously fitted quality heads."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from remaining_stages import COHORT, HERE, ROOT, RUN, TASK

OUT = RUN / "Q1_devtest_frozen_2023"
TRUTH = ROOT / "manifests/official_35fcbaf"
AUDIO = ROOT / "assets/nthu_staging/castella/M2D_audio"
TEXT = ROOT / "assets/castella/m2d2025_f32_v1/text"
CONFIG = ROOT / "manifests/kaist_native_v1/O23.yml"
KAIST = TASK / "upstream/kaist/checkpoints/system3_seed2023.pth"
MODELS = {"Q1Native": 9, "Q1HOnlyNative": 4, "WHUFrozenNative": 31}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def lines(path, values):
    with path.open("w", encoding="utf8") as f:
        for v in values:
            f.write(json.dumps(v, ensure_ascii=False, allow_nan=False)+"\n")


def freeze():
    if (OUT / "protocol.json").exists():
        return
    weights = {}
    for name, epoch in MODELS.items():
        win = read(RUN / name / "calibration_200.json")
        if win["best_epoch"] != epoch or sha(win["model"]) != win["model_sha256"]:
            raise ValueError(name)
        weights[name] = dict(epoch=epoch, path=win["model"], sha256=win["model_sha256"],
                             validation_selection_sha=sha(RUN / name / "calibration_200.json"))
    split = TRUTH / "castella_test_release.jsonl"
    test = [{k:r[k] for k in ("qid","vid","duration","query")} for r in rows(split)]
    vids = {r["vid"] for r in test}
    qids = {r["qid"] for r in test}
    assert len(qids)==len(test)==1347 and len(vids)==566
    for s in ("train","val"):
        known = rows(TRUTH / f"castella_{s}_release.jsonl")
        assert not vids.intersection(r["vid"] for r in known) and not qids.intersection(r["qid"] for r in known)
    hashes = {"audio_1hz": {}, "text": {}}
    for vid in sorted(vids):
        p = AUDIO / (vid+".npz")
        hashes["audio_1hz"][p.name] = sha(p)
    for q in sorted(qids):
        p = TEXT / ("qid"+q+".npz")
        got = sha(p)
        receipt = ROOT / "manifests/m2d2025_f32_v1/castella/text" / (p.stem+".json")
        if read(receipt)["sha256"] != got:
            raise ValueError(q)
        hashes["text"][p.name]=got
    with tempfile.TemporaryDirectory(dir=RUN,prefix="Q1_devtest_lock_") as tmp:
        folder = Path(tmp) / "payload"
        folder.mkdir()
        lines(folder/"test_metadata.jsonl",test)
        dump(folder/"input_hashes.json",hashes)
        dump(folder/"protocol.json",dict(utc=datetime.now(timezone.utc).isoformat(),phase="fixed before any test predictions",
             study="CASTELLA development-testing, previously selected frozen quality heads",
             primary="Q1Native minus Q1HOnlyNative, R1@0.7; matched split, video cluster 5000 draws seed 62026",
             reference=["KAIST","WHUFrozenNative"],beta=.5,selection="none on test",use_gt="scoring after prediction seal only",
             n_queries=len(test),n_recordings=len(vids),overlap_train_or_val=0,
             audio_dir=str(AUDIO),text_dir=str(TEXT),source_change="NTHU M2D_audio vs validation local-waveform M2D",
             native_available_local_wavs_cache=sum((TEXT.parent/"audio_1hz"/(v+".npz")).is_file() for v in vids),
             feature_hashes_sha=sha(folder/"input_hashes.json"),test_metadata_sha=sha(folder/"test_metadata.jsonl"),
             annotation_sha=sha(split),models=weights,kaist_checkpoint=str(KAIST),kaist_sha=sha(KAIST),config_sha=sha(CONFIG),
             head_code_sha=sha(__file__),detector_code_sha=sha(TASK/"runner/o23.py"),
             io_code_sha=sha(TASK/"runner/detector_io.py"),validation_reference_code_sha=sha(TASK/"quality_rank.py"),
             evaluator_sha=sha(HERE/"whu_evaluate.py"),seed=2023,precision="FP32",tf32=False,native_batch=100,slots=10))
        folder.rename(OUT)
    print(OUT/"protocol.json",sha(OUT/"protocol.json"),flush=True)


def slot_features(blob, duration):
    h, scores = blob["h"], blob["scores"]
    cw = blob["refined"]
    xx = np.column_stack((cw[:,0] - cw[:,1]/2, cw[:,0]+cw[:,1]/2))*duration
    centers = blob["centers"]
    memory = blob["memory"][blob["valid"].astype(bool)]
    assert len(memory)==len(centers)
    left,right = xx.T[:,:,None]
    inside = (left <= centers) & (centers < right)
    outside = (~inside) & (left-10 <= centers) & (centers < right+10)
    def pool(mask):
        return mask.astype(np.float32) @ memory / np.maximum(1,mask.sum(1,keepdims=True))
    return h,(h+pool(inside)-pool(outside)).astype(np.float32),scores


def infer():
    import torch
    from torch import nn
    from priority_rank import original_head, publish, read_split, VAL_F1
    from detector_io import seed_all
    import o23

    lock = read(OUT/"protocol.json")
    assert sha(__file__)==lock["head_code_sha"] and sha(CONFIG)==lock["config_sha"] and sha(KAIST)==lock["kaist_sha"]
    assert sha(TASK/"runner/o23.py")==lock["detector_code_sha"] and sha(TASK/"runner/detector_io.py")==lock["io_code_sha"]
    assert sha(TASK/"quality_rank.py")==lock["validation_reference_code_sha"]
    assert sha(OUT/"test_metadata.jsonl")==lock["test_metadata_sha"] and sha(OUT/"input_hashes.json")==lock["feature_hashes_sha"]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(3)
    seed_all(2023)
    dest = OUT/"predictions"
    if dest.is_dir():
        return
    # Reproduce original context extraction bit-for-bit on all 338 validation queries.
    old = read_split(VAL_F1,TRUTH/"castella_val_release.jsonl",COHORT/"val.txt")
    index = {r["qid"]:r for r in rows(VAL_F1/"index.jsonl")}
    for j,item in enumerate(old[3]):
        r=index[item["qid"]]
        with np.load(VAL_F1/r["file"]) as f:
            _,z,fg=slot_features(f,r["duration"])
        np.testing.assert_array_equal(z,old[0][j].numpy())
        np.testing.assert_array_equal(fg,old[1][j])

    f1 = OUT/"native"
    if not f1.exists():
        o23.run(argparse.Namespace(config=CONFIG,checkpoint=KAIST,device="cuda",split="test",test_manifest=OUT/"test_metadata.jsonl",
                threads=4,microbatch=100,out=f1,allow_partial=False,qids=None,shape_map=None,receipts=None,audio_dir=AUDIO,text_dir=TEXT))
    meta=rows(OUT/"test_metadata.jsonl")
    index=rows(f1/"index.jsonl")
    native=rows(f1/"test_preds.jsonl")
    assert [r["qid"] for r in meta]==[r["qid"] for r in index]==[r["qid"] for r in native]
    manifest=read(f1/"manifest.json")
    assert manifest["count"]==1347 and manifest["complete_native_batches"] and not manifest["missing_lengths_estimated"]
    assert manifest["checkpoint_sha256"]==lock["kaist_sha"] and manifest["split_sha256"]==lock["test_metadata_sha"]
    expected={group+"/"+name:v for group,items in read(OUT/"input_hashes.json").items() for name,v in items.items()}
    assert expected==read(f1/"features.json")
    hidden, context, fg, pred, base = [], [], [], [], []
    for item,row,m in zip(index,native,meta):
        path=f1/item["file"]
        assert item["head_lengths_verified"] and sha(path)==item["sha256"] and row["vid"]==m["vid"]
        with np.load(path) as blob:
            h,z,p=slot_features(blob,m["duration"])
            rank=blob["rank"]
            np.testing.assert_array_equal(blob["slot_id"],np.arange(10))
            np.testing.assert_array_equal(np.argsort(-p,kind="stable"),rank)
        w=np.array(row["pred_relevant_windows"])
        np.testing.assert_array_equal(w[:,2],[float(f"{s:.4f}") for s in p[rank]])
        hidden.append(h)
        context.append(z)
        fg.append(p)
        pred.append(dict(qid=m["qid"],vid=m["vid"],query=m["query"],spans=w[np.argsort(rank),:2].tolist()))
        base.append(dict(**row,rank_to_slot=rank.tolist()))
    fg=np.stack(fg)
    h,z=[torch.from_numpy(np.stack(x)).cuda() for x in (hidden,context)]
    with tempfile.TemporaryDirectory(dir=OUT,prefix="seal_") as tmp:
        work=Path(tmp)/"predictions"
        work.mkdir()
        lines(work/"KAIST.jsonl",base)
        for name,spec in lock["models"].items():
            assert sha(spec["path"])==spec["sha256"]
            ck=torch.load(spec["path"],map_location="cpu",weights_only=True)
            assert ck["epoch"]==spec["epoch"]
            model=(nn.Sequential(nn.Linear(256,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,1)) if name=="WHUFrozenNative" else original_head()).cuda()
            model.load_state_dict(ck["model"])
            model.eval()
            with torch.inference_mode():
                q=model(z if name=="Q1Native" else h).squeeze(-1).sigmoid().cpu().numpy()
            s=fg*np.power(q,lock["beta"])
            assert np.isfinite(s).all()
            publish(work/(name+".jsonl"),pred,np.argsort(-s,axis=1,kind="stable"),s)
            np.save(work/(name+"_quality.npy"),q)
        dump(work/"seal.json",dict(utc=datetime.now(timezone.utc).isoformat(),protocol_sha=sha(OUT/"protocol.json"),
             relative_hashes={p.name:sha(p) for p in sorted(work.iterdir())},native_index_sha=sha(f1/"index.jsonl"),
             verified_validation_context_inputs=338,verified_test_slots=13470))
        work.rename(dest)
    print(dest/"seal.json",flush=True)


def score_test():
    from whu_evaluate import detailed,compare
    lock=read(OUT/"protocol.json")
    folder=OUT/"predictions"
    seal=read(folder/"seal.json")
    assert seal["protocol_sha"]==sha(OUT/"protocol.json") and all(sha(folder/n)==v for n,v in seal["relative_hashes"].items())
    assert sha(HERE/"whu_evaluate.py")==lock["evaluator_sha"] and sha(TRUTH/"castella_test_release.jsonl")==lock["annotation_sha"]
    truth={r["qid"]:r for r in rows(TRUTH/"castella_test_release.jsonl")}
    native={r["qid"]:r for r in rows(folder/"KAIST.jsonl")}
    data,summary={},{}
    oracle=None
    for name in ("KAIST",*MODELS):
        p={r["qid"]:r for r in rows(folder/(name+".jsonl"))}
        data[name],summary[name]=detailed(truth,native,p,expected_oracle=oracle)
        oracle=summary[name]["oracle"]
        assert [r["oracle"] for r in data[name]]==[r["oracle"] for r in data["KAIST"]]
    pairs={}
    for name,base in (("Q1Native","Q1HOnlyNative"),("Q1Native","WHUFrozenNative"),("Q1Native","KAIST"),("WHUFrozenNative","KAIST"),("Q1HOnlyNative","KAIST")):
        pairs[name+"_minus_"+base]=compare(data[name],data[base])
    dest=OUT/"results"
    with tempfile.TemporaryDirectory(dir=OUT,prefix="scored_") as tmp:
        work=Path(tmp)/"results"
        work.mkdir()
        lines(work/"per_query.jsonl",(dict(qid=q,vid=truth[q]["vid"],models={name:values[i] for name,values in data.items()}) for i,q in enumerate(truth)))
        dump(work/"summary.json",dict(n=len(truth),recordings=len({r["vid"] for r in truth.values()}),models=summary,paired=pairs,protocol_sha=seal["protocol_sha"],seal_sha=sha(folder/"seal.json")))
        if dest.is_dir():
            assert sha(dest/"summary.json")==sha(work/"summary.json") and sha(dest/"per_query.jsonl")==sha(work/"per_query.jsonl")
        else:
            work.rename(dest)
    print([(k,v["first"],v["map"]) for k,v in summary.items()],oracle,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("action",choices=("freeze","infer","score"))
    {"freeze":freeze,"infer":infer,"score":score_test}[p.parse_args().action]()

