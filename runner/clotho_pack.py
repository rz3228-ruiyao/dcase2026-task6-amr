"""Losslessly pack the selected Clotho train/val feature arrays for random access."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
import zlib

import numpy as np
import torch

from detector_io import CONFIG, config, digest, write_json
from basic_utils import l2_normalize_np_array

ROOT = Path(os.environ.get("DCASE_ROOT", "data"))
PACK = ROOT/"runs/single_session/clotho_features_v1"


def build(out):
    opt = config(CONFIG/"P200.yml","cpu")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"index.json").is_file():
        return
    external = ROOT/"assets/nthu_staging/clotho"
    rows = [json.loads(line) for split in ("train","val") for line in
            Path(getattr(opt,split+"_path")).read_text(encoding="utf8").splitlines()]
    recordings = {r["vid"]:r for r in rows}
    queries = {"qid"+r["qid"]:r for r in rows}
    index = {}
    stats = {}
    with zipfile.ZipFile(external/"M2D.zip") as archive:
        crc = {Path(i.filename).stem:i.CRC for i in archive.infolist() if
               Path(i.filename).parent.name=="M2D_audio" and "__MACOSX" not in i.filename and i.filename.endswith(".npz")}
    for name,folder,items,key in (("audio",external/"M2D_audio",recordings,"features"),
                                  ("text",Path(opt.t_feat_dir),queries,"last_hidden_state")):
        offset = 0
        part = out/(name+".f32.part")
        index[name] = {}
        hasher = hashlib.sha256()
        with part.open("wb") as stream:
            for i,(key_id,meta) in enumerate(items.items()):
                path = folder/(key_id+".npz")
                stamp = path.stat()
                data = path.read_bytes()
                sha = hashlib.sha256(data).hexdigest()
                if name == "audio":
                    if zlib.crc32(data)!=crc[key_id]:
                        raise ValueError(f"External archive CRC differs: {path}")
                else:
                    receipt_path = ROOT/"manifests/m2d2025_f32_v1/clotho-moment/text"/(key_id+".json")
                    receipt = json.loads(receipt_path.read_bytes())
                    if receipt["sha256"]!=sha or receipt["source"]!={"query":meta["query"],"vid":meta["vid"]}:
                        raise ValueError(f"Text provenance differs: {path}")
                with np.load(io.BytesIO(data)) as f:
                    x = f[key]
                if (x.ndim!=2 or x.shape[1]!=768 or x.dtype!=np.float32 or not np.isfinite(x).all()
                    or not 0<len(x)<=(300 if name=="audio" else 32)):
                    raise ValueError(f"Unexpected tensor {path}: {x.shape} {x.dtype}")
                buf = x.tobytes(order="C")
                stream.write(buf)
                hasher.update(buf)
                index[name][key_id]=[offset,len(x)]
                stats[str(path)]=[stamp.st_size,stamp.st_mtime_ns,sha]
                offset += len(x)
                if i%4000==0:
                    print(name,i,len(items),flush=True)
        if digest(part)!=hasher.hexdigest():
            raise IOError(f"Pack readback mismatch: {part}")
        os.replace(part,out/(name+".f32"))
        index[name+"_sha256"] = hasher.hexdigest()
    write_json(out/"input_stats.json",stats)
    write_json(out/"index.json.part",index)
    os.replace(out/"index.json.part",out/"index.json")


def attach(ds, root=PACK):
    index = json.loads((root/"index.json").read_bytes())
    arrays = {k:np.memmap(root/(k+".f32"),dtype=np.float32,mode="r").reshape(-1,768) for k in ("audio","text")}
    def rows(kind,key):
        start,n = index[kind][key]
        return arrays[kind][start:start+n]
    def audio(vid):
        x = rows("audio",vid)[:ds.max_a_l]
        return torch.from_numpy(l2_normalize_np_array(x))
    ds._get_audio_feat_by_vid = audio
    ds._get_query_feat_by_qid = lambda qid: rows("text","qid"+qid).copy()


if __name__ == "__main__":
    build(PACK)
