"""Recover just the 61 cropped test-time recordings. No writes to the shared feature tree."""
from protocol import (enter, read, write, status, healthy, digest, OUT, DATA, REPO, AUDIO, OVER)
import sys

def main():
    enter('features')
    sys.path.insert(0,str(REPO/'features'))
    import fine_extract as fe
    import torch, numpy as np
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    assert digest(fe.CHECKPOINT)==read(fe.RECEIPT)['sha256'][str(fe.CHECKPOINT)]
    targets=sorted(read(DATA/'runs/full_version/full_test/overlay.json')['testtime_recordings'])
    assert len(targets)==61
    enc=fe.Columns()
    done={}
    def extract(v,check):
        key='m2d2025_f32_v1' if check else 'm2d2025_f32_v1_testtime'
        meta=read(DATA/'manifests'/key/'castella/audio_2hz_odd'/f'{v}.json')['source']
        rec={k:meta[k] for k in ('vid','U','N','D','T')}
        rec.update(wav=[DATA/'raw/castella/test'/f'{v}.wav'],raw=meta['raw_sha256'])
        assert rec['vid']==v and rec['U']==min(rec['N'],int(rec['D']*fe.SR))
        _,wave=fe.W.decode(rec)
        result={}
        for kind,grid in [('even','audio_1hz'),('odd','audio_2hz_odd')]:
            cs=fe.W.centres(rec,kind)
            with np.load(OVER/grid/f'{v}.npz') as coarse:
                assert len(coarse['features'])>=len(cs)
            tok=enc(wave,cs).astype(np.float16)
            assert tok.shape==(len(cs),7,768) and np.isfinite(tok).all()
            if check:
                with np.load(AUDIO/'fine160'/kind/f'{v}.npz') as ref:
                    np.testing.assert_allclose(tok,ref['tokens'],rtol=1e-3,atol=1e-4)
            else:
                dest=OUT/'fine'/kind/f'{v}.npz'
                fe.save_tokens(dest,tok)
                result[kind]=digest(dest)
        return result
    checks=sorted(v.stem for v in (OVER/'audio_1hz').glob('*.npz') if v.stem not in targets
                  and (DATA/'raw/castella/test'/f'{v.stem}.wav').is_file())[:2]
    assert len(checks)==2
    for v in checks: extract(v,True)
    status('feature_replay_ok',checks=checks)
    for j,v in enumerate(targets,1):
        healthy()
        done[v]=extract(v,False)
        status('features',completed=j,total=len(targets))
    write(OUT/'features.json',dict(files=done,check=checks))
    status('features_ready',recordings=len(done))

if __name__=='__main__': main()
