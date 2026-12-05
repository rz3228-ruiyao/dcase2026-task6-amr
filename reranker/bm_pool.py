"""All-BiMamba candidate pool pool3M (CPU). Pre-registered 12/05 (shared notes, "全 BiMamba 最终系统（RRM）+ 两块逐项消融").

Same construction as swap.py / pool3.py, but BOTH of our routes come from the BiMamba detectors of report 22:
  source 2 (overlapping window) <- RM2023, source 3 (2 s window) <- WM2023, caches in rerank_v2/xfit/cache.
KAIST orange (0) and green (1) are pool3ctl's, untouched.
Checks (always): queries equal pool3's; every KAIST candidate equals pool3's; on val the route's own top-1 / top-10 coverage must
equal report 22 (R 137 / 221, W 124 / 200 on 341) -> the re-exported caches are the report-22 detectors.
Usage: bm_pool.py      Output: RUN/inputs/pool3M_{train,val,test}.pt + pool3M_manifest.json
"""
import json

import torch

from common import RUN, digest, hit
from swap import build, same

X = RUN / "xfit" / "cache"
DET = {"R": "RM2023", "W": "WM2023"}
SRC = {"R": 2, "W": 3}
EXPECT = {"R": (137, 221), "W": (124, 200)}
SHA = {"train": "191e5cfe28a5e55b536f503c2bbeca4e7ec1c8df3884c25fedbfb2cb1f3516d2",   # pool3M as built and used for all results
       "val": "789dc1f276a7f81e161a6f8260dbb5cf442db05928c1f69b038d72a12f0ceaa8",
       "test": "e600b3425c46fa2f2d4e1f3ab3c43a2b88d9eb25afeaf78b9a95a9013efb6d6a"}


def main():
    man = dict(code_sha256=digest(__file__), det=DET, splits={},
               seal={r: json.loads((X / f"{d}_seal.json").read_text(encoding="utf8")).get("epoch") for r, d in DET.items()})
    for split in ("train", "val", "test"):
        new = build(split, {r: X / f"{d}_{split}_native.jsonl" for r, d in DET.items()})
        ref_path = RUN / "inputs" / f"pool3_{split}.pt"   # older pool, not in the data release: check skipped there,
        if ref_path.exists():                              # the output SHA-256 is checked instead (below)
            ref = torch.load(ref_path, weights_only=False)
            assert [x["qid"] for x in new] == [y["qid"] for y in ref]
            for x, y in zip(new, ref):
                keep = [i for i in range(len(y["boxes"])) if int(y["source"][i]) < 2]
                assert keep == [i for i in range(len(x["boxes"])) if int(x["source"][i]) < 2]
                same(x, y, keep)
        path = RUN / "inputs" / f"pool3M_{split}.pt"
        torch.save(new, path)
        assert digest(path) == SHA[split], (split, "rebuilt pool3M differs from the released one")
        info = dict(n=len(new), mean_pool=sum(len(x["boxes"]) for x in new) / len(new), sha256=digest(path))
        if split != "test":
            info["pool_cover"] = sum(any(hit(b, x["windows"]) for b in x["boxes"]) for x in new)
            for r, s in SRC.items():
                sel = lambda x: [i for i in range(len(x["boxes"])) if int(x["source"][i]) == s]
                info[f"{r}_top1"] = sum(hit(x["boxes"][sel(x)[0]], x["windows"]) for x in new)
                info[f"{r}_cover"] = sum(any(hit(x["boxes"][i], x["windows"]) for i in sel(x)) for x in new)
            if split == "val":
                for r, (t1, cv) in EXPECT.items():
                    assert (info[f"{r}_top1"], info[f"{r}_cover"]) == (t1, cv), (r, info)
        man["splits"][split] = info
        print(split, json.dumps(info), flush=True)
    (RUN / "inputs" / "pool3M_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
