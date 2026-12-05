"""Later quick-screen stages. Read once when quick_queue starts; restart the controller to pick up new stages."""
import os
from pathlib import Path

from common import HERE, RUN, OLD, PY, read, load, gpu

CLAPENV = HERE.parents[1] / "direction1/cache/clapenv/Scripts/python.exe"
A1, A2 = OLD / "formal2023_G2R", OLD / "formal2023_W2"


def d2_probe():
    if not (RUN / "d2_probe/summary.json").is_file():
        gpu("D2_probe", CLAPENV, "-B", "-X", "utf8", HERE / "d2_probe.py")


def a3_cache(arm, folder):
    if not (RUN / "a3/cache" / f"{arm}_seal.json").is_file():
        gpu("A3_cache_" + arm, PY, "-B", "-X", "utf8", HERE / "a3_cache.py", arm, folder)


def a3_head():
    if not (RUN / "a3/head/result.json").is_file():
        gpu("A3_head", PY, "-B", "-X", "utf8", HERE / "a3_head.py")


def a3_summary():
    import quick_queue
    result = read(RUN / "a3/head/result.json")
    quick_queue.summarize("A3", Path(result["predictions"]))


def wide_odd():
    if not (RUN / "features/audio_2s_2hz_odd_manifest.json").is_file():
        gpu("Extract_2s_2hz_odd", CLAPENV, "-B", "-X", "utf8", HERE / "extract_wide_odd.py")


def a4():
    import quick_queue
    return quick_queue.train("A4", "G2R", "fusion_variants:a4")


def a4_summary():
    import quick_queue
    quick_queue.summarize("A4", RUN / "A4")


def local_arm(arm, fine_dir=None):
    if load(RUN / arm / "progress.json").get("completed_epochs") == 200:
        return
    gpu(arm, PY, "-B", "-X", "utf8", HERE / "b4_local.py", arm, *([fine_dir] if fine_dir else []))


def local_summary(arm):
    import quick_queue
    quick_queue.summarize(arm, RUN / arm)


def fine_tokens():
    # D2 decision (user, 2026-11-22): only B4; B1/B2/B3 cut. Method: each 1 s window alone, frequency-mean columns.
    if not (RUN / "features/fine_win_mean_manifest.json").is_file():
        gpu("Extract_fine_win_mean", CLAPENV, "-B", "-X", "utf8", HERE / "extract_fine.py", "win", "mean")


D3ENV = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6") + "/envs/d3enc/Scripts/python.exe")


def d3_extract(name):
    if (RUN / "features/d3" / f"{name}_manifest.json").is_file():
        return
    python = CLAPENV if name == "laion" else D3ENV
    gpu("D3_" + name, python, "-B", "-X", "utf8", HERE / "d3_extract.py", name)


def d3_probe():
    if not (RUN / "d3_screen/probe/summary.json").is_file():
        gpu("D3_probe", PY, "-B", "-X", "utf8", HERE / "d3_probe.py", "openflam", "msclap", "laion", "beats", "eat", "passt", "wavlm")


def stages():
    return [
        ("D2_probe", d2_probe),
        ("A3_cache_A1", lambda: a3_cache("A1", A1)),
        ("A3_cache_A2", lambda: a3_cache("A2", A2)),
        ("A3_head", a3_head),
        ("A3_summary", a3_summary),
        ("Extract_2s_2hz_odd", wide_odd),
        ("A4", a4),
        ("A4_summary", a4_summary),
        ("B4c", lambda: local_arm("B4c")),
        ("B4c_summary", lambda: local_summary("B4c")),
        ("Extract_fine_win_mean", fine_tokens),
        ("B4", lambda: local_arm("B4", str(RUN / "features/fine_win_mean"))),
        ("B4_summary", lambda: local_summary("B4")),
        *[("D3_extract_" + e, (lambda e=e: d3_extract(e))) for e in ("msclap", "laion", "beats", "eat", "passt", "wavlm")],
        ("D3_probe", d3_probe),
        # User-approved "推进第一条": candidate-box jitter for the local refinement head (calibrated in b5/calibration.json).
        ("B5c", lambda: local_arm("B5c")),
        ("B5c_summary", lambda: local_summary("B5c")),
        ("B5", lambda: local_arm("B5", str(RUN / "features/fine_win_mean"))),
        ("B5_summary", lambda: local_summary("B5")),
        # D3 decision: C2 with MS-CLAP and with PaSST (zero-init projection added to the M2D audio input).
        *[stage for enc in ("msclap", "passt") for stage in c2_stages(enc)],
    ]


def c2_stages(enc):
    arm, variant = "C2_" + enc, "c2_" + enc
    def check():
        if not (RUN / "c2_checks" / (variant + ".json")).is_file():
            gpu(arm + "_epoch0", PY, "-B", "-X", "utf8", HERE / "c2_check.py", variant)
    def train():
        import quick_queue
        return quick_queue.train(arm, "G1", "fusion_variants:" + variant)
    def summary():
        import quick_queue
        quick_queue.summarize(arm, RUN / arm)
    return [(arm + "_epoch0", check), (arm, train), (arm + "_summary", summary)]

