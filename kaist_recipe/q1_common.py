"""Paths and helpers shared by the Q1 quality-head scripts (rank_calibration.py, priority_rank.py).

Repo-only: in our working tree these names were imported from a local-refinement-head script that is not part of this
repository; the definitions below are the same ones.
"""
import os
from pathlib import Path

from detector_io import digest, seed_all, write_json
from train_detector import save_atomic

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DCASE_ROOT", "D:/DCASE2026_Task6"))
RUN = ROOT/"runs/single_session"
COHORT = RUN/"castella_matched_v1"
VAL_F1 = ROOT/"runs/native/O23/2023/v1/val_wav_cuda171"
LABELS = ROOT/"manifests/official_35fcbaf"

__all__ = ["HERE", "ROOT", "RUN", "COHORT", "VAL_F1", "LABELS", "digest", "seed_all", "write_json", "save_atomic"]
