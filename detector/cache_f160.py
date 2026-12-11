"""xfit_cache.py for a detector trained with train_f160.py (pre-registered 12/10, shared notes "160 ms 输入同等条件重测").

Usage: cache_f160.py ARM RUN_DIR OUT_DIR
Reads RUN_DIR.fine160.json, patches the dataset as in training, wraps cache_v.build's model in FineModel and loads the full
saved state (best.pth "train_model": base detector + branch). cache_v's own check (validation must reproduce the stored
selected-epoch export exactly) then also checks the branch path.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    arm, folder, out = sys.argv[1:4]
    os.environ["FINE160"] = Path(folder).with_name(Path(folder).name + ".fine160.json").read_text(encoding="utf8")
    sys.path.insert(0, str(HERE))
    import fv_common  # noqa: F401
    import fine160_branch
    fine160_branch.patch_dataset()
    import cache_v
    cache_v.OUT = Path(out)
    original = cache_v.build

    def build(f):
        cfg, ck, opt, model, rate = original(f)
        wrapped = fine160_branch.FineModel(model, fine160_branch.cfg()).cuda().eval()
        wrapped.load_state_dict(ck["train_model"], strict=True)
        return cfg, ck, opt, wrapped, rate
    cache_v.build = build
    cache_v.main(arm, folder)
