"""Continue seed 2023's complete ten-epoch pretraining prefix at the formal 200-epoch budget."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from remaining_stages import RUN, TASK, load


def key(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def migrate():
    src=RUN/"P1_resumed"
    dest=RUN/"formal2023_P1"
    if dest.exists():
        if not (dest/"extension.json").is_file():
            raise FileExistsError(dest)
        return
    cfg=load(src/"config.json")
    native=cfg.pop("native")
    old_key=cfg.pop("run_key")
    if (key(cfg)!=old_key or cfg["epochs"]!=10 or cfg["seed"]!=2023 or cfg["exp"]!="P1"
        or cfg["tf32"] or cfg["bf16"] or cfg["logical_batch"]!=32 or cfg["microbatch"]!=32):
        raise ValueError("Ten-epoch source configuration changed")
    for sources in (cfg["code_sha"],cfg["speed_sha"],{"accelerated_ops.py":cfg["accelerated_ops_sha"]}):
        for file,expected in sources.items():
            if sha(TASK/"runner"/file)!=expected:
                raise ValueError(f"Training implementation changed: {file}")
    prefix={k:cfg.pop(k) for k in ("prefix_run_key","prefix_checkpoint_sha")}
    cfg["epochs"]=200
    new_key=key(cfg)
    last=torch.load(src/"last.pth",map_location="cpu",weights_only=True)
    best=torch.load(src/"best.pth",map_location="cpu",weights_only=True)
    if (last["run_key"]!=old_key or best["run_key"]!=old_key or last["epoch"]!=10 or last["progress"]
        or not 1<=best["epoch"]<=10 or best["hits"]!=last["best_hits"]
        or load(src/"progress.json")["completed_epochs"]!=10):
        raise ValueError("Source checkpoint boundary differs")
    with tempfile.TemporaryDirectory(dir=RUN,prefix="extend_P1_") as tmp:
        work=Path(tmp)/"payload"
        work.mkdir()
        for name in ("last","best"):
            ck=last if name=="last" else best
            ck["run_key"]=new_key
            torch.save(ck,work/(name+".pth"))
        for file in ("features.json","input_stats.json","progress.json"):
            shutil.copyfile(src/file,work/file)
        # Finished epoch outputs are immutable; only per-epoch files are shared.
        for e in range(1,11):
            folder=f"epoch_{e:03d}"
            shutil.copytree(src/folder,work/folder,copy_function=os.link)
        (work/"config.json").write_text(json.dumps(dict(cfg,run_key=new_key,native=native),indent=2),encoding="utf8")
        (work/"extension.json").write_text(json.dumps(dict(old_key=old_key,new_key=new_key,prefix=prefix,
                  seed=2023,source_epoch=10,source_last_sha256=sha(src/"last.pth"),source_best_sha256=sha(src/"best.pth"),
                  new_last_sha256=sha(work/"last.pth"),reason="Only the training horizon extends to 200 epochs."),indent=2),encoding="utf8")
        work.rename(dest)


if __name__=="__main__":
    migrate()
