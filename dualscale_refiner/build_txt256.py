"""Build `txt256_{train,val,test}.pt` from `memory_w2.0_*.pt` and frozen KAIST `system3_seed2023.pth`.

What `txt256_{split}.pt` is:
  A dict `{qid: Float16Tensor(L, 256)}` storing each query's token sequence after passing
  the raw 768-d M2D-CLAP text tokens (`item["text"]` inside `memory_w2.0_{split}.pt`)
  through the frozen 2-layer `input_txt_proj` of KAIST System 3 (`system3_seed2023.pth`):
    LayerNorm(768) -> Linear(768 -> 256) -> ReLU -> LayerNorm(256) -> Linear(256 -> 256)

Only the `input_txt_proj.*` weights are loaded from `system3_seed2023.pth`, so this runs on
CPU in a few seconds without requiring Mamba/Triton kernels.

Usage (from repository root):
  python -B dualscale_refiner/build_txt256.py \
      --kaist-ckpt /path/to/system3_seed2023.pth \
      --memory-dir /path/to/runs/rerank_v2/inputs \
      --out-dir dualscale_refiner/cache
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from torch import nn

PKG = Path(__file__).resolve().parent
REPO = PKG.parent
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO / "upstream/kaist/src"))

from qd_detr import LinearLayer


def load_kaist_txt_proj(ckpt_path, txt_dim=768, hidden_dim=256):
    """Instantiate KAIST System 3's 2-layer `input_txt_proj` and load its frozen weights."""
    proj = nn.Sequential(
        LinearLayer(txt_dim, hidden_dim, layer_norm=True, dropout=0.5, relu=True),
        LinearLayer(hidden_dim, hidden_dim, layer_norm=True, dropout=0.5, relu=False),
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("model", raw) if isinstance(raw, dict) else raw
    prefix = "input_txt_proj."
    sub = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
    if not sub:
        raise KeyError(f"No '{prefix}*' weights found in {ckpt_path}")
    proj.load_state_dict(sub, strict=True)
    proj.eval()
    return proj


@torch.inference_mode()
def build_split(proj, memory_pt, out_pt, max_q_l=32):
    items = torch.load(memory_pt, map_location="cpu", weights_only=False)
    out = {}
    for it in items:
        t768 = it["text"][:max_q_l].float()
        t256 = proj(t768).half().cpu()
        out[it["qid"]] = t256
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_pt)
    print(f"[build_txt256] wrote {out_pt} ({len(out)} queries)", flush=True)
    return out


def _default_kaist_ckpt():
    candidates = [
        WORKSPACE / "AMR-temporal-scale-saliency-reuse/checkpoints/system3_seed2023.pth",
        Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6")) / "checkpoints/system3_seed2023.pth",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return str(candidates[0])


def _default_memory_dir():
    if (PKG / "cache/memory_w2.0_test.pt").is_file():
        return str(PKG / "cache")
    dcase_root = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
    return str(dcase_root / "runs/rerank_v2/inputs")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kaist-ckpt", type=Path, default=Path(_default_kaist_ckpt()),
                    help="Path to released KAIST System 3 checkpoint (system3_seed2023.pth)")
    ap.add_argument("--memory-dir", type=Path, default=Path(_default_memory_dir()),
                    help="Directory containing memory_w2.0_{train,val,test}.pt")
    ap.add_argument("--out-dir", type=Path, default=PKG / "cache",
                    help="Output directory for txt256_{train,val,test}.pt")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                    choices=["train", "val", "test"])
    ap.add_argument("--verify-against", type=Path, default=None,
                    help="Optional existing directory containing txt256_*.pt to verify numerical match")
    args = ap.parse_args()

    proj = load_kaist_txt_proj(args.kaist_ckpt)
    for sp in args.splits:
        mem_pt = args.memory_dir / f"memory_w2.0_{sp}.pt"
        out_pt = args.out_dir / f"txt256_{sp}.pt"
        built = build_split(proj, mem_pt, out_pt)
        if args.verify_against is not None:
            ref = torch.load(args.verify_against / f"txt256_{sp}.pt", map_location="cpu", weights_only=False)
            assert set(built.keys()) == set(ref.keys()), f"{sp}: qid mismatch"
            max_diff = 0.0
            for qid in built:
                assert built[qid].shape == ref[qid].shape, (sp, qid, built[qid].shape, ref[qid].shape)
                d = float((built[qid].float() - ref[qid].float()).abs().max().item())
                if d > max_diff:
                    max_diff = d
            print(f"[verify {sp}] n={len(built)} max_abs_diff={max_diff:.6f}", flush=True)


if __name__ == "__main__":
    main()
