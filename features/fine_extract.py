"""Extract seven M2D columns per one-second window, at both hop offsets."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

import win_extract as W
from extract import CHECKPOINT, ROOT, SR
from portable_m2d import PortableM2D

FINE = ROOT / "assets/castella/fine160"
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


def save_tokens(path, tokens):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "wb") as f:
        np.savez(f, tokens=tokens.astype(np.float16))
    os.replace(part, path)

def run():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    recs = W.recordings()
    enc = Columns()
    start, done = perf_counter(), 0
    with ThreadPoolExecutor(3) as pool:
        for rec, wave in pool.map(W.decode, recs):
            for kind in ("even", "odd"):
                tok_path = FINE / kind / (rec["vid"] + ".npz")
                cs = W.centres(rec, kind)
                cols = enc(wave, cs)
                save_tokens(tok_path, cols)
            done += 1
            if done % 50 == 0 or done == len(recs):
                print(json.dumps(dict(recordings=done, of=len(recs), elapsed_s=round(perf_counter() - start, 1))), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
