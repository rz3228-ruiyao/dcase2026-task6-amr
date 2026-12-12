"""Pure-160ms Dual-Scale Boundary Contrast Refiner (+/-0.5 s & +/-1.2 s) plug-in for dcase2026-task6-amr."""
from .model import KEEP_IDX, SHIFTS, MinimalDualScaleRefiner
from .refine import refine_pool

__all__ = ["MinimalDualScaleRefiner", "SHIFTS", "KEEP_IDX", "refine_pool"]
