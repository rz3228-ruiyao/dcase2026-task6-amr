"""Canonical detector trainer plus the QG/G validation observer (from 全量组合训练/train_full.py), for the full version.

The stock trainer only allows the BiGRU variant (R1) with P1/G1. Here main() is recompiled in memory with that guard
widened to G2R (1 s window, 0.5 s hop); train_detector.py on disk is unchanged and everything else is identical.
The 2 s / 1 s-hop arm runs as exp G1 on the audio_2s_1hz directory, which is exactly what W2 does.
"""
import ast
from pathlib import Path
import sys
import time

from fv_common import HERE, OLD, read  # also puts runner/ and kaist_recipe/ on sys.path
import joint_fusion as fusion
import train_detector as trainer


def install(out, validation_ids, device):
    folder = out / "fusion_selection"
    expected = validation_ids.read_text(encoding="utf-8-sig").splitlines()
    spec = read(OLD / "Q1Native/calibration_200.json")
    protocol = dict(selection="QG R1@0.7; raw G secondary; earliest maximum",
                    windows=[40, 200], beta=.5, threshold=.5, q1=spec["model_sha256"],
                    qids=fusion.digest(validation_ids), count=len(expected),
                    readout=fusion.digest(fusion.__file__), observer=fusion.digest(__file__),
                    saliency=fusion.digest(fusion.SOURCE))
    old = fusion.load(folder / "protocol.json")
    if old and old != protocol:
        raise ValueError("Validation observer or input changed")
    if not old and fusion.load(out / "progress.json").get("completed_epochs", 0):
        raise ValueError("Missing validation trajectory")
    qhead, proposal = fusion.head(device), fusion.upstream()
    evaluate_native = trainer.evaluate

    def evaluate(model, dataset, config, experiment, microbatch):
        fusion.dump(folder / "protocol.json", protocol)
        epoch = fusion.load(out / "progress.json").get("completed_epochs", 0) + 1
        entries = []
        forward_native = trainer.apply_model
        def forward(*args):
            with fusion.capture() as captured:
                result = forward_native(*args)
            entries.extend(fusion.read_batch(result, captured, args[2], model.rate, qhead, proposal)[0])
            return result
        start = time.perf_counter()
        trainer.apply_model = forward
        try:
            result = evaluate_native(model, dataset, config, experiment, microbatch)
        finally:
            trainer.apply_model = forward_native
        if [r["qid"] for r in entries] != expected:
            raise ValueError("Validation order or coverage changed")
        truth = {r["qid"]: r for r in dataset.data}
        scores = {arm:sum(fusion.hits70({"pred_relevant_windows":fusion.windows(r,arm)[:1]},
                                        truth[r["qid"]])[0] for r in entries) for arm in ("QG","G")}
        path = folder / f"epoch_{epoch:03d}_predictions.jsonl"
        fusion.lines(path, entries)
        previous = [read(folder / f"epoch_{i:03d}.json") for i in range(1,epoch)]
        row = dict(epoch=epoch, **scores, n=len(entries), predictions=str(path),
                   predictions_sha=fusion.digest(path), validation_seconds=time.perf_counter()-start)
        if any(row[arm] > max((r[arm] for r in previous), default=-1) for arm in scores):
            ck = folder / f"epoch_{epoch:03d}_best.pth"
            trainer.save_atomic(folder, ck.name, dict(model=model.native.state_dict(), epoch=epoch))
            row.update(model=str(ck), model_sha256=fusion.digest(ck))
        fusion.dump(folder / f"epoch_{epoch:03d}.json", row)
        if epoch in (40,200):
            curve = [*previous,row]
            fusion.lines(folder / f"curve_{epoch}.jsonl", curve)
            for arm in scores:
                best = max(curve, key=lambda r:r[arm])
                fusion.dump(folder / f"{arm}_{epoch}.json", dict(best, best_epoch=best["epoch"],
                            best_hits=best[arm], current_hits=row[arm], horizon=epoch))
        return result
    trainer.evaluate = evaluate


GUARD = 'exp not in (("P1", "G1") if a.variant == "R1" else ("G1",))'
WIDE = 'exp not in (("P1", "G1", "G2R") if a.variant == "R1" else ("G1",))'


def widen_r1_guard():
    text = Path(trainer.__file__).read_text(encoding="utf8")
    assert text.count(GUARD) == 1
    tree = ast.parse(text.replace(GUARD, WIDE))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    module = ast.Module(body=[fn], type_ignores=[])
    exec(compile(module, trainer.__file__, "exec"), trainer.__dict__)  # same globals, so observer patches still apply


def main():
    def option(name):
        return sys.argv[sys.argv.index(name)+1]
    install(Path(option("--out")), Path(option("--val-qids")), option("--device"))
    widen_r1_guard()
    source = ast.parse(Path(trainer.__file__).read_text(encoding="utf8"))
    entry = source.body[-1]
    assert isinstance(entry,ast.If) and ast.unparse(entry.test) == "__name__ == '__main__'"
    source.body = entry.body
    exec(compile(source,trainer.__file__,"exec"),dict(vars(trainer)))


if __name__ == "__main__":
    main()

