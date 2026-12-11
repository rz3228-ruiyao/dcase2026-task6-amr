"""gmem.py (58d3ce43) on another candidate pool (CPU). Pre-registered 11/30 (shared notes, "每一路检测器比 BiGRU / BiMamba").
Identical construction to gmem.py's main, with the base pool given by --base instead of the fixed pool3sem:
  training query in part j <- PREFIX{j} (trained without part j); val / test version k <- PREFIX{k}; 4 segments re-read with
  build.segments(w = 2.0) (xmem.reread, which asserts segmask equals the base's).
Checks:
  --check            base pool3sem, fam R2023f, f4, stride 2 must reproduce pool3semrxm's segs / segmask exactly (all files)
  base != pool3sem   every candidate whose box and source equal the reference pool's (--ref, default pool3sem) at the same
                     index must carry the same 6 extra scalars (12/11: pool3sem_*.pt no longer on disk; fine160 uses --ref pool3Msem)
                     (i.e. xin.py sem treated the shared candidates identically)
Usage: gmemb.py --base POOL --fam PREFIX --parts f4 --out NAME [--stride S] | gmemb.py --check
"""
import argparse
import json

import torch

from common import RUN, digest
from gmem import TRAIN_LIST, memories, part_of
from xmem import SPLITS, XF, link, reread, save


def build(base_name, fam, parts, stride, out):
    """Yields (file name, items) one file at a time (keeps memory low), then the loaded base pools as ("base", base)."""
    part, n = part_of(parts)
    trained = {k: set((XF / "folds" / TRAIN_LIST[parts].format(k)).read_text(encoding="utf8").split()) for k in range(n)}
    base = {sp: torch.load(RUN / "inputs" / f"{base_name}_{sp}.pt", weights_only=False) for sp in SPLITS}
    tr = base["train"]; pq = {it["qid"]: part[it["vid"]] for it in tr}
    oof = {}
    for k in range(n):
        need = {q for q, p in pq.items() if p == k}
        assert need and not (need & trained[k]), k
        mem = memories(XF / "cache" / f"{fam}{k}_train.pt", stride, need)
        for it in tr:
            if it["qid"] in need:
                oof[it["qid"]] = reread(it, mem[it["qid"]])
        del mem
    yield f"{out}_train", [oof[it["qid"]] for it in tr]
    del oof
    for sp in ("val", "test"):
        for k in range(n):
            mem = memories(XF / "cache" / f"{fam}{k}_{sp}.pt", stride)
            yield f"{out}_{sp}_v{k}", [reread(it, mem[it["qid"]]) for it in base[sp]]
            del mem
    yield "base", base


def extra_check(base, man, ref_name="pool3sem"):
    if not all((RUN / "inputs" / f"{ref_name}_{sp}.pt").exists() for sp in SPLITS):   # older pool, not in the data release
        man["extra_check"] = dict(reference=ref_name, skipped="reference pool not present"); return
    ref = {sp: torch.load(RUN / "inputs" / f"{ref_name}_{sp}.pt", weights_only=False) for sp in SPLITS}
    shared = 0
    for sp in SPLITS:
        assert [x["qid"] for x in base[sp]] == [y["qid"] for y in ref[sp]], sp
        for x, y in zip(base[sp], ref[sp]):
            idx = [i for i in range(min(len(x["boxes"]), len(y["boxes"])))
                   if x["boxes"][i] == y["boxes"][i] and int(x["source"][i]) == int(y["source"][i])]
            assert torch.equal(x["extra"][idx], y["extra"][idx]), (sp, x["qid"])
            shared += len(idx)
    man["extra_check"] = dict(reference=ref_name, shared_candidates=shared, ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base"); ap.add_argument("--fam"); ap.add_argument("--parts", choices=TRAIN_LIST, default="f4")
    ap.add_argument("--out"); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--check", action="store_true")
    ap.add_argument("--ref", default="pool3sem")
    a = ap.parse_args()
    if a.check:
        for name, items in build("pool3sem", "R2023f", "f4", 2, "pool3semrxm"):
            if name == "base":
                continue
            ref = torch.load(RUN / "inputs" / f"{name}.pt", weights_only=False)
            assert len(ref) == len(items)
            for x, y in zip(items, ref):
                assert x["qid"] == y["qid"] and torch.equal(x["segs"], y["segs"]) and torch.equal(x["segmask"], y["segmask"]), (name, x["qid"])
            print("check ok", name, len(items), flush=True)
        return
    man = dict(code_sha256=digest(__file__), base=a.base, fam=a.fam, parts=a.parts, stride=a.stride, files={})
    for name, items in build(a.base, a.fam, a.parts, a.stride, a.out):
        if name == "base":
            base = items
        else:
            save(items, name, man)
        del items
    for sp in ("val", "test"):
        link(f"{a.out}_{sp}_v0", f"{a.out}_{sp}", man)
    if a.base != "pool3sem":
        extra_check(base, man, a.ref)
    (RUN / "inputs" / f"{a.out}_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
