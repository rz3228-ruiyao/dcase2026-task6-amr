"""train_xm.py, unchanged, plus a record of every epoch's per-query validation first hits (pre-registered 12/10, item 7:
how optimistic is picking the best epoch on the same validation set). train.py and train_xm.py are not modified: this
wraps train.evaluate, which train.main calls once per epoch (with_map False) and once at the end (with_map True).
Writes <run>/epoch_first.json = {qids, vids, first: [[0/1 per query] per epoch]}.
Usage: curve_xm.py <train_xm.py arguments>
"""
import json
import sys

import train as T
from common import RUN

name = sys.argv[sys.argv.index("--name") + 1]
_evaluate, epochs = T.evaluate, []


def evaluate(items, scores, with_map=False):
    m, per = _evaluate(items, scores, with_map=with_map)
    if not with_map:
        epochs.append(per)
    return m, per


T.evaluate = evaluate
import train_xm  # noqa: E402,F401  (runs the training, exactly as train_xm.py would)

assert epochs, name
qids = [r["qid"] for r in epochs[0]]
assert all([r["qid"] for r in e] == qids for e in epochs)
(RUN / "runs" / name / "epoch_first.json").write_text(json.dumps(dict(
    qids=qids, vids=[r["vid"] for r in epochs[0]], first=[[r["first"] for r in e] for e in epochs])), encoding="utf8")
