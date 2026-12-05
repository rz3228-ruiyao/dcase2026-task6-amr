"""cache_v.py with its output folder redirected (for the cross-fitted fold detectors; nothing else changes).

Usage: xfit_cache.py ARM RUN_DIR OUT_DIR
"""
import sys
from pathlib import Path

import cache_v

if __name__ == "__main__":
    arm, folder, out = sys.argv[1:4]
    cache_v.OUT = Path(out)
    cache_v.main(arm, folder)
