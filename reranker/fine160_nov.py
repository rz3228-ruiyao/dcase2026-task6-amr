"""160 ms branch on the NON-overlapping 1 s grid (user 12/11 12:05: "加跑非重叠窗"). Validation only. Resumable.

Host = K2023: the non-overlapping BiMamba detector (kfit_queue.kdetector: train_v.py, exp G1, audio_1hz, parent formal2023_P1,
seed 2023, 200 epochs, full cohort/train.txt). Its 160 ms columns are fine160/even (fine160_branch.py, G1 path).
 1  self-check: K2023's command through train_f160.py with the branch off ("strip"), 2 epochs -> epoch 1-2 val_preds must be
    byte-equal to K2023's own records (as the overlapping-window self-check was against RM2023)
 2  F160Kg: the overlapping arm's winner config (gate, hidden 128, 7 columns, no context), K2023 command, seed 2023, 200 epochs
 3  detector table (fine160_queue.det_row): K2023, F160Kg, and for reference RM2023 x 3 seeds and F160g
    -> analysis/fine160_nov_detectors.json
Pre-registered before the run: go on to the system level (final pool + 10 F160Kg candidates vs final pool + 10 K2023 candidates,
12 re-ranker seeds each) only if F160Kg's first-place hits exceed K2023's by >= 6 (more than the overlapping detector's 3-seed
spread, 132-137). That step needs ~8 GB of D: (two pools), so the queue stops here and the user decides on disk space.
"""
import json

from audit_queue import AN, trained
from xfit_queue import X
from common import labels
from ex_queue import INP
from fine160_queue import FVDIR, R_SEEDS, batch, check_stop, det_row, detector_cmd, event

HOST = "K2023"
GATE = dict(kind="gate", hidden=128, groups=7, ctx=0)


def g1_cmd(name, epochs, cfg):
    """fine160_queue.detector_cmd (the RM2023 command) with exp G2R -> G1: then it is exactly K2023's command
    (same audio_1hz, text, parent, receipts, seed and options; only the argument order differs)."""
    n, cmd, cwd = detector_cmd(name, epochs, 2023, cfg)
    i = cmd.index("--exp")
    assert cmd[i + 1] == "G2R"
    cmd[i + 1] = "G1"
    return n, cmd, cwd


def self_check():
    done = AN / "fine160_nov_selfcheck.json"
    if done.exists():
        return
    name = "F160Kstrip2"
    if not (X / name / "epoch_002" / "val_preds.jsonl").exists():
        batch(f"f160_{name}", [g1_cmd(name, 2, dict(kind="strip", hidden=128, groups=7, ctx=0))])
    rows = {}
    for e in (1, 2):
        a = (X / HOST / f"epoch_{e:03d}" / "val_preds.jsonl").read_bytes()
        b = (X / name / f"epoch_{e:03d}" / "val_preds.jsonl").read_bytes()
        rows[e] = dict(val_preds_equal=a == b)
        assert a == b, e
    done.write_text(json.dumps(rows, indent=1), encoding="utf8")
    event("fine160_nov_selfcheck_ok")


def main():
    check_stop()
    event("fine160_nov_start")
    self_check()
    if not trained("F160Kg"):
        batch("f160_det_F160Kg", [g1_cmd("F160Kg", 200, GATE)])
        check_stop()
    assert trained("F160Kg")
    import torch
    qids = [it["qid"] for it in torch.load(INP / "pool3Msemkrmxm_d3_val.pt", weights_only=False)]
    truth = {q: [tuple(w) for w in r["relevant_windows"]] for q, r in labels("val").items()}
    rows = {n: det_row(n, qids, truth) for n in [HOST, "F160Kg", *R_SEEDS, "F160g"]}
    assert rows[HOST]["first"] == 130 and rows[HOST]["top10"] == 190, rows[HOST]   # measured 12/11 before the run
    d = rows["F160Kg"]["first"] - rows[HOST]["first"]
    out = dict(qids=len(qids), rows=rows, first_gain_over_host=d, rule="system level only if gain >= 6",
               system_level=d >= 6)
    (AN / "fine160_nov_detectors.json").write_text(json.dumps(out, indent=1), encoding="utf8")
    event("fine160_nov_done", first_gain=d, system_level=d >= 6)


if __name__ == "__main__":
    main()
