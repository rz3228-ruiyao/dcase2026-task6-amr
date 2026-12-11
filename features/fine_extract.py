"""160 ms columns of the overlapping 1 s windows (pre-registered 12/10, shared notes "160 ms 输入同等条件重测").

The windows are exactly the overlapping-window detector's (win_extract.recordings / decode / centres: 1 s windows, centres
"even" = SR/2 + k*SR, "odd" = SR + k*SR, zeros outside [0, U)). Each window is encoded by the frozen M2D-CLAP; its patch
tokens [5 freq, 7 time, 768] are averaged over frequency and mapped to CLAP space by the semantic projection
(backbone.audio_proj), as fine_160ms/d2_probe.fine_columns "win" / "mean" (the 11/24 fine_win_mean tokens).

Outputs
  ROOT/assets/castella/fine160/even/<vid>.npz   tokens [T, 7, 768] float16   (arm B, Route 1 branch input)
  ROOT/assets/castella/fine160/odd/<vid>.npz    tokens [T-1, 7, 768] float16
  winext/C160/audio_1hz, winext/C160/audio_2hz_odd   column 4 of each window (0.48-0.64 s), float32 [T or T-1, 768],
      with receipts under manifests/winext/castella/C160 and hard-linked text receipts  (arm A, detector exp G2R)

  fine_extract.py check [N]   even-window columns vs the existing fine_win_mean on N recordings (interior seconds)
  fine_extract.py run         all recordings (idempotent)
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import win_extract as W
from extract import CHECKPOINT, RECEIPT, ROOT, SR, publish, sha
from portable_m2d import PortableM2D

FINE = ROOT / "assets/castella/fine160"
OLD_FINE = ROOT / "runs/quick_screen/features/fine_win_mean"
CENTRE_COL = 3
BATCH = 64


class Columns:
    def __init__(self):
        self.model = PortableM2D(str(CHECKPOINT), flat_features=True).cuda().eval()

    @torch.inference_mode()
    def __call__(self, wave, cs):
        padded = np.pad(wave, SR // 2)
        windows = np.lib.stride_tricks.sliding_window_view(padded, SR)
        out = np.empty((len(cs), 7, 768), np.float32)
        for i in range(0, len(cs), BATCH):
            x = torch.from_numpy(np.ascontiguousarray(windows[cs[i:i + BATCH]])).cuda()
            emb = self.model.encode(x)                                  # flat (freq, time) order
            b, n, d = emb.shape
            tok = emb.reshape(b, 5, n // 5, d).mean(1)                  # [B, 7, 768]
            assert tok.shape[1] == 7, tok.shape
            proj = self.model.backbone.audio_proj(tok.reshape(b * 7, 1, d))
            out[i:i + b] = proj.reshape(b, 7, -1).float().cpu().numpy()
        return out


def signature():
    return {"weights": sha(RECEIPT), "code": sha(Path(__file__)), "device": "cuda", "column": CENTRE_COL}


def save_tokens(path, tokens):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez(f, tokens=tokens.astype(np.float16))
    os.replace(part, path)


def check(count):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    have = {p.stem for p in OLD_FINE.glob("*.npz")}
    recs = [r for r in W.recordings() if r["vid"] in have]
    pick = recs[:: max(1, len(recs) // count)][:count]
    enc = Columns()
    worst, cos = 0.0, 1.0
    for rec in pick:
        _, wave = W.decode(rec)
        got = enc(wave, W.centres(rec, "even"))
        with np.load(OLD_FINE / (rec["vid"] + ".npz")) as f:
            ref, mask = f["tokens"], f["mask"]
        n = min(len(got), len(ref)) - 1                     # interior seconds (the last one may be trimmed at U)
        m = mask[:n]
        a, b = got[:n][m], ref[:n][m]
        worst = max(worst, float(np.abs(a - b).max()))
        c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        cos = min(cos, float(c.min()))
    print(json.dumps(dict(recordings=len(pick), max_abs_diff=worst, min_cosine=cos)), flush=True)
    assert worst < 1e-2, worst


def run():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    print(json.dumps(dict(text_receipt_links=W.link_tree(W.OLD_REC / "text", W.NEW_REC / "C160" / "text", "*.json"))), flush=True)
    recs = W.recordings()
    enc = Columns()
    start, done = perf_counter(), 0
    with ThreadPoolExecutor(3) as pool:
        for rec, wave in pool.map(W.decode, recs):
            for kind, grid in (("even", "audio_1hz"), ("odd", "audio_2hz_odd")):
                tok_path = FINE / kind / (rec["vid"] + ".npz")
                path = W.NEW / "C160" / grid / (rec["vid"] + ".npz")
                receipt = W.NEW_REC / "C160" / grid / (rec["vid"] + ".json")
                cs = W.centres(rec, kind)
                meta = dict(vid=rec["vid"], raw_sha256=rec["raw"], N=rec["N"], U=rec["U"], T=rec["T"], D=rec["D"],
                            width=SR, centers=cs.tolist(), column=CENTRE_COL)
                if tok_path.exists() and receipt.exists() and path.exists():
                    r = json.loads(receipt.read_text(encoding="utf8"))
                    if r["source"] == meta and r["recipe"] == signature() and r["sha256"] == sha(path):
                        continue
                cols = enc(wave, cs)
                save_tokens(tok_path, cols)
                centre = np.ascontiguousarray(cols[:, CENTRE_COL])
                publish(path, centre, "features")
                publish(receipt, {"source": meta, "recipe": signature(), "shape": list(centre.shape), "dtype": "float32",
                                  "sha256": sha(path)}, None)
            done += 1
            if done % 50 == 0 or done == len(recs):
                print(json.dumps(dict(recordings=done, of=len(recs), elapsed_s=round(perf_counter() - start, 1))), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    if sys.argv[1] == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    else:
        run()
