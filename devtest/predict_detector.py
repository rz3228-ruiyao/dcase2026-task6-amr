"""Replay validation OR export the six frozen native proposal sets (dl_mid)."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
from protocol import (PAIR, SRC, DATA, TRAIN, OLD, DET, OUT, OFFICIAL, OVER,
                      detector, digest, enter, healthy, read, rows, status, write)
from receipts import begin, seal

def load_fine(files):
    import torch
    import numpy as np
    spec = importlib.util.spec_from_file_location('fine160_branch', PAIR/'fine160_branch.py')
    fine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fine
    spec.loader.exec_module(fine)
    store = fine.Store
    assert not set(store.vids).intersection(files)
    store.vids = sorted(set(store.vids).union(files))
    store.index = {v:i for i,v in enumerate(store.vids)}
    store.data = {}
    for vid in files:
        both = []
        for grid in ('even','odd'):
            with np.load(OUT/'fine'/grid/f'{vid}.npz') as f:
                both.append(torch.from_numpy(f['tokens']))
        store.data[store.index[vid]] = tuple(both)
    fine.patch_dataset()
    return fine

def predict(model, grid, cfg, ids):
    import torch, cache_v
    output = {}
    with torch.inference_mode():
        loader = torch.utils.data.DataLoader(grid, batch_size=16, collate_fn=cache_v.start_end_collate)
        for metas, data in loader:
            healthy()
            args, _ = cache_v.prepare_batch_inputs(data, 'cuda')
            out = cache_v.apply_model(model, args, metas, None, cfg['exp'])
            scores = out['pred_logits'].softmax(-1)[...,0]
            for i, meta in enumerate(metas):
                s = scores[i].float().cpu()
                spans = out['pred_spans'][i].float().cpu()
                assert torch.isfinite(s).all() and torch.isfinite(spans).all()
                order = s.argsort(descending=True, stable=True)
                row, _ = cache_v.prediction(meta, spans, s, order, meta['duration'])
                assert row['qid'] not in output and len(row['pred_relevant_windows'])==10
                output[row['qid']] = row
    assert list(output)==list(ids)
    return output

def compare(new, path, expected_hash):
    assert digest(path)==expected_hash
    old = rows(path)
    assert list(new)==list(old)
    drift = 0.
    for q, row in new.items():
        a,b = row['pred_relevant_windows'], old[q]['pred_relevant_windows']
        assert len(a)==len(b)==10
        for x,y in zip(a,b):
            assert x[:2]==y[:2] and abs(x[2]-y[2])<=2e-4, (q,x,y)
            drift = max(drift, abs(x[2]-y[2]))
    return drift

def export_test(name, spec, opt, cfg, model, missing):
    import fv_common as fv, controlled
    from detector_io import StartEndDataset
    path = fv.INPUTS/'test.jsonl'
    official = rows(OFFICIAL)
    meta = rows(path)
    assert set(official)==set(meta) and all('relevant_windows' not in r for r in meta.values())
    assert all(meta[q]['vid']==official[q]['vid'] for q in official)
    audio = OVER / Path(cfg['audio_dir']).name
    ds = StartEndDataset(str(path), str(audio), opt.t_feat_dir, opt.max_q_l, opt.max_a_l,
                         opt.ctx_mode, opt.clip_length, opt.max_windows, opt.span_loss_type, False)
    idx = {r['qid']:r for r in ds.data}
    first = fv.cohort('test')
    keep = set(first)
    second = [q for q in meta if q not in keep and q not in missing]
    assert len(keep)==len(first)==1185 and not keep.intersection(missing) and len(second)==148
    live = {}
    for ids in (first,second):
        ds.data = [idx[q] for q in ids]
        grid = controlled.GridDataset(ds,cfg['exp'])
        part = predict(model,grid,cfg,ids)
        if ids is first and spec['arm']=='R':
            cache = OLD/'xfit/cache'
            info = read(cache/f'{name}_seal.json')
            assert info['weight_sha']==spec['sha256']
            compare(part,cache/f'{name}_test_native.jsonl',info['splits']['test']['native_sha256'])
        live.update(part)
    assert set(live)==set(official)-missing and len(live)==1333
    assert all(live[q]['vid']==official[q]['vid'] for q in live)
    path = OUT/'detectors'/f'{name}.json'
    write(path, {q:live[q] for q in official if q in live})
    return dict(n=len(live), sha256=digest(path))

def main(check):
    stage = 'detector_check' if check else 'detectors_ready'
    plan = enter(stage+'_start')
    begin(stage)
    files = read(OUT/'features.json')['files']
    assert len(files)==61
    for vid, pair in files.items():
        assert set(pair)=={'even','odd'}
        for grid,h in pair.items():
            assert digest(OUT/'fine'/grid/f'{vid}.npz')==h, (vid,grid)
    sys.path.insert(0,str(SRC/'完全版'))
    import fv_common as fv, cache_v
    assert fv.ROOT.resolve()==DATA.resolve()
    result, fine = {}, None
    # The fine branch patches GridDataset globally. Finish the three R runs first.
    for name in DET:
        healthy()
        spec = plan['detectors'][name]
        status(stage+'_running', model=name, done=len(result), total=len(DET))
        folder = detector(name)
        if spec['arm']=='RG':
            os.environ['FINE160'] = (TRAIN/'xfit'/f'{name}.fine160.json').read_text('utf8')
            if fine is None:
                fine = load_fine(files)
            assert fine.cfg()==dict(kind='gate',hidden=128,groups=7,ctx=0)
        else:
            assert fine is None
        cfg, ck, opt, model, rate = cache_v.build(folder)
        assert rate==2 and ck['epoch']==spec['epoch']
        if fine is not None:
            model = fine.FineModel(model, fine.cfg()).cuda().eval()
            model.load_state_dict(ck['train_model'],strict=True)
        if check:
            ids = fv.cohort('val')
            assert len(ids)==341
            out = predict(model,cache_v.split_dataset(opt,'val',cfg),cfg,ids)
            ref = folder/f"epoch_{ck['epoch']:03d}/val_preds.jsonl"
            delta = compare(out,ref,read(folder/'calibration_200.json')['predictions_sha256'])
            result[name] = dict(n=len(out), max_score_delta=delta)
        else:
            result[name] = export_test(name,spec,opt,cfg,model,set(plan['fallback']))
        del ck, model
    seal(stage,result)
    status(stage,done=len(result))

if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--predict',action='store_true')
    main(cli.parse_args().check)
