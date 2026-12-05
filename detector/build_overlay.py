"""Feature overlay for the full-1,347 dev-test inference (hardlinks, no copies; source trees untouched).

audio_1hz from m2d2025_f32_v1; audio_2hz_odd / audio_2s_1hz from m2d2025_f32_v1 where it exists, otherwise from the
test-time tree (overrun recordings, extract_testtime.py). Records which source each file came from.
"""
import json
import os
from fv_common import ROOT, RUN, INPUTS, FEAT, GRIDS, lines, save

OVER = ROOT / "assets/castella/m2d2025_f32_v1_full1347"
TESTTIME = ROOT / "assets/castella/m2d2025_f32_v1_testtime"


def main():
    vids = sorted({r["vid"] for r in lines(INPUTS / "test.jsonl")})
    origin, absent = {}, []
    for g in GRIDS:
        (OVER / g).mkdir(parents=True, exist_ok=True)
        for v in vids:
            src = next((p for p in (FEAT / g / f"{v}.npz", TESTTIME / g / f"{v}.npz") if p.is_file()), None)
            if src is None:
                absent.append((g, v))
                continue
            dst = OVER / g / f"{v}.npz"
            if not dst.exists():
                os.link(src, dst)
            assert os.path.samefile(src, dst)
            origin.setdefault(v, {})[g] = "testtime" if src.parent.parent == TESTTIME else "m2d2025_f32_v1"
    complete = [v for v in vids if len(origin.get(v, {})) == len(GRIDS)]
    out = dict(tree=str(OVER), recordings=len(vids), complete=len(complete),
               testtime_recordings=sorted(v for v, o in origin.items() if "testtime" in o.values()),
               absent=sorted({v for _, v in absent}))
    save(RUN / "full_test/overlay.json", out)
    print(json.dumps({k: (len(x) if isinstance(x, list) else x) for k, x in out.items()}))


if __name__ == "__main__":
    main()
