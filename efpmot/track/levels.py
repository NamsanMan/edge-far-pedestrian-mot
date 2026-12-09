# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Per-level threshold (efpmot 0.3.0, results/V2.md): post-processing only, no retraining.

S3x keeps the boxes of near pedestrians but scores them lower on its P4 level than plain YOLOv8n does. The per-level
threshold divides the score of every P4 / P5 detection by r (capped at 1) after NMS, so the effective tracker threshold of
those levels becomes r times the tracker threshold; P3 detections are left as they are, and r = 1 changes nothing. r is a per-model setting: it is
chosen together with the tracker threshold on held-out sequences (scripts/level_threshold.py: leave-one-sequence-out over
R_GRID, ties go to r = 1). On DSEC every S3x model picks r = 1. On KITTI, S3x trained with P3 gradient damping alone
picks 0.5-1.0 depending on the seed. S3x-v2 does not need it: its near-range distillation restores the P4 / P5 scores,
and it is used with r = 1 (results/V2.md).

Needs a detection cache with the level column: efpmot.train.export_dets(..., with_level=True) adds a 7th column with the
head level of each detection (0 = P3, 1 = P4, 2 = P5).
"""
from __future__ import annotations

import numpy as np

R_GRID = (1.0, 0.8, 0.65, 0.5)


def rescale(dets, r: float) -> np.ndarray:
    """float32 [N, 7] (x1, y1, x2, y2, score, class, level) -> float32 [N, 6] with the P4 / P5 scores divided by r (at most 1)"""
    if not 0.0 < float(r) <= 1.0:
        raise ValueError(f"r must lie in (0, 1], got {r}")
    d = np.asarray(dets, np.float32)
    if d.size and (d.ndim != 2 or d.shape[1] != 7):
        raise ValueError(f"the per-level threshold needs detections with a level column ([N, 7]), got shape {d.shape}; "
                         "export with with_level=True")
    d = d.reshape(-1, 7).copy()
    hi = d[:, 6] >= 1
    d[hi, 4] = np.minimum(1.0, d[hi, 4] / float(r))
    return d[:, :6]
