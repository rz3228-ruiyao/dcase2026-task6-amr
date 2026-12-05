"""Run named, explicitly selected stages of the single-GPU follow-up queue."""
import os
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
TASK=HERE.parent
ROOT=Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
RUN=ROOT/"runs/single_session"
COHORT=RUN/"castella_matched_v1"
STOP=HERE/"STOP_REQUESTED"


def gpu(name, python, script, *args):
    subprocess.run([sys.executable,"-B",str(TASK/"gpu_job.py"),"--single-session","--name",name,"--",
                    str(python),"-B","-X","utf8",str(script),*map(str,args)],check=True)


def load(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def stage(name, until):
    if STOP.is_file():
        return
    out=RUN/name
    if name=="formal2023_P1" and not out.exists():
        from extend_pretrain import migrate
        migrate()
    progress=load(out/"progress.json")
    done=progress.get("completed_epochs",0)
    if done>=until:
        return
    if name in ("L1C","L2R","Q1"):
        if name=="Q1":
            gpu(name,sys.executable,HERE/"rank_calibration.py",until)
        else:
            gpu(name,sys.executable,HERE/"local_calibration.py",1 if name=="L1C" else 2,until)
    elif name in ("OpenFLAM-pilot","OpenFLAM-features"):
        enc=TASK.parent/"direction1/cache/clapenv/Scripts/python.exe"
        extra=["--limit","2"] if name.endswith("pilot") else []
        gpu(name,enc,TASK/"features/openflam_audio.py","--cohort",COHORT,*extra)
        return
    else:
        seed=2023
        parent=RUN/"P1_resumed"
        exp="G1"
        variant=None
        stage_goal=200
        if name.startswith("formal"):
            seed_text,exp=name.removeprefix("formal").split("_")
            seed=int(seed_text)
            if seed not in (2023,42,17) or exp not in ("P1","G1","G2I","G2R","W2") or (exp=="W2" and seed!=2023):
                raise ValueError(name)
            parent=RUN/f"formal{seed}_P1"
        elif name in ("matched42_G1","matched42_G2I","matched42_G2R","matched42_W2"):
            exp=name.split("_",1)[1]
            seed=42
            parent=RUN/"formal2023_P1"
        elif name in ("D0","D1","K1"):
            variant=name
        elif name in ("BiGRU-P1","BiGRU"):
            variant="R1"
            if name.endswith("-P1"):
                exp,stage_goal="P1",10
            parent=RUN/"BiGRU-P1"
        elif name=="W2":
            exp="W2"
        elif name!="OpenFLAM":
            raise ValueError(name)
        pretrain=exp=="P1"
        steps=1022 if pretrain else 35
        if not pretrain:
            expected=200 if name.startswith(("formal","matched42_")) else 10
            if load(parent/"progress.json").get("completed_epochs")!=expected:
                raise ValueError(f"Parent has not completed {expected} epochs: {parent}")
        args=["--exp",exp,"--seed",seed,"--epochs",stage_goal,"--microbatch",32,"--logical-batch",32,
              "--device","cuda","--fast-dn","--batched-boundary","--checkpoint-every",128,"--stop-file",STOP,"--out",out]
        if variant:
            args+=["--variant",variant]
        if variant!="R1":
            args+=["--triton"]
        if pretrain:
            args+=["--pack",RUN/"clotho_features_v1","--audio-dir",ROOT/"assets/nthu_staging/clotho/M2D_audio",
                   "--source","Clotho_NTHU_audio_local_token_text"]
        else:
            args+=["--parent",parent/"best.pth","--allow-partial","--cache","--eval-microbatch",16,
                   "--train-qids",COHORT/"train.txt","--val-qids",COHORT/"val.txt","--calibration"]
            if name=="OpenFLAM":
                args+=["--audio-dir",ROOT/"assets/castella/openflam_1s_v1/audio_1hz","--source","OpenFLAM_frozen_1s_same_waveform_fixed35fcbaf"]
            else:
                args+=["--receipts",ROOT/"manifests/m2d2025_f32_v1/castella","--source","same_waveform_fixed35fcbaf"]
        if (out/"last.pth").is_file():
            args+=["--resume"]
        if until<stage_goal:
            args+=["--updates-per-job",(until-done)*steps-math.ceil(progress.get("next",0)/32)]
        joint=(name.startswith(("formal2023_","matched42_")) and not pretrain
               and load(HERE/"限时方案.json").get("joint_validation",False))
        gpu(name,sys.executable,HERE/"train_joint.py" if joint else TASK/"runner/train_detector.py",*args)
    if not STOP.is_file() and load(out/"progress.json").get("completed_epochs")!=until:
        raise RuntimeError(f"{name} stopped before requested epoch {until}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stages",nargs="+",help="One or more stage:ending-epoch arguments")
    for spec in p.parse_args().stages:
        if STOP.is_file():
            break
        name,until=spec.rsplit(":",1)
        stage(name,int(until))
