"""train_v.py with the Route 1 160 ms branch (fine160_branch.py; pre-registered 12/10, shared notes "160 ms 输入同等条件重测").

Usage: train_f160.py CONFIG_JSON <exactly the train_v.py arguments>
CONFIG_JSON goes to the environment variable FINE160 and is written to <--out>.fine160.json (beside the run folder); the dataset is patched
before train_v.py runs, and "--variant fine160_branch:make" is appended. Nothing on disk in train_v.py / runner changes.
"""
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    config, rest = sys.argv[1], sys.argv[2:]
    os.environ["FINE160"] = json.dumps(json.loads(config), sort_keys=True)
    sys.path.insert(0, str(HERE))
    import fv_common  # noqa: F401  (puts runner/ and kaist_recipe/ on sys.path, as train_v.py does)
    import fine160_branch
    fine160_branch.cfg()
    fine160_branch.patch_dataset()
    out = Path(rest[rest.index("--out") + 1])
    saved = out.with_name(out.name + ".fine160.json")       # beside the run folder: the trainer creates <--out> itself
    if saved.exists():
        assert json.loads(saved.read_text(encoding="utf8")) == json.loads(os.environ["FINE160"]), "config changed on resume"
    else:
        saved.write_text(os.environ["FINE160"], encoding="utf8")
    if "--variant" not in rest:
        rest += ["--variant", "fine160_branch:make"]
    sys.argv = [str(HERE / "train_v.py"), *rest]
    runpy.run_path(str(HERE / "train_v.py"), run_name="__main__")
