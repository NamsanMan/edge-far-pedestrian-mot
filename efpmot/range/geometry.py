# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Monocular position of an object on the road plane from its 2D box (pinhole camera, no learned depth).

Coordinates: camera 0 of KITTI (X to the right, Z forward, metres), the frame of the KITTI 3D labels.
Cues (z = forward distance, h = box height in px, v_b = box bottom row, f, cx, cy = intrinsics):
  height  Z = f * H_obj / h                 a prior on the real object height H_obj (pedestrian about 1.7 m)
  ground  Z = f * H_cam / (v_b - cy)        the object stands on a flat road, camera H_cam above it, optical axis level
  fused   inverse-variance mean of the two (noise model below); falls back to height when the bottom lies above the horizon
Lateral X = (u_centre - cx) * Z / f - bx.

Noise model (relative standard deviation of Z), used by the fusion and by the Kalman filter:
  height  sqrt((sqrt(2) * px / h)^2 + REL_H^2)       px = box-edge noise in native pixels, REL_H = spread of object heights
  ground  sqrt(px^2 + PITCH_PX^2) / (v_b - cy)       PITCH_PX = horizon jitter (vehicle pitch, road slope) in pixels
"""
from __future__ import annotations

import numpy as np

METHODS = ("height", "ground", "fused")
REL_H = 0.07        # pedestrian height spread (about 12 cm on 1.7 m); cars 0.07 as well (KITTI car heights 1.4-1.7 m)
PITCH_PX = 4.0      # horizon jitter in native pixels (about 0.3 degree at f = 720)
MIN_DROP = 2.0      # ground cue needs the box bottom at least this many pixels below the horizon


def ranges(boxes: np.ndarray, K: dict, method: str, obj_h: float, cam_h: float, px: float):
    """boxes [N, 4] native px -> (X [N], Z [N], sigma_Z [N], sigma_X [N]); NaN where the method gives no estimate.
    K = calib.intrinsics(seq); px = box-edge noise (native px, e.g. native / canvas width for a detector box)."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    h = np.maximum(b[:, 3] - b[:, 1], 1.0)
    u = (b[:, 0] + b[:, 2]) / 2
    drop = b[:, 3] - K["cy"]
    z_h = K["fy"] * obj_h / h
    r_h = np.sqrt((np.sqrt(2) * px / h) ** 2 + REL_H ** 2)
    ok_g = drop > MIN_DROP
    z_g = np.where(ok_g, K["fy"] * cam_h / np.maximum(drop, MIN_DROP), np.nan)
    r_g = np.where(ok_g, np.sqrt(px ** 2 + PITCH_PX ** 2) / np.maximum(drop, MIN_DROP), np.nan)
    if method == "height":
        Z, r = z_h, r_h
    elif method == "ground":
        Z, r = z_g, r_g
    elif method == "fused":
        w_h = 1 / r_h ** 2
        w_g = np.where(ok_g, 1 / np.where(ok_g, r_g, 1.0) ** 2, 0.0)
        # fuse in log space (both cues are multiplicative), relative variance = 1 / (w_h + w_g)
        lz = (w_h * np.log(z_h) + w_g * np.log(np.where(ok_g, z_g, 1.0))) / (w_h + w_g)
        Z, r = np.exp(lz), np.sqrt(1 / (w_h + w_g))
    else:
        raise ValueError(f"method must be one of {METHODS}")
    X = (u - K["cx"]) * Z / K["fx"] - K["bx"]
    sZ = r * Z
    sX = np.sqrt((np.abs(X) * r) ** 2 + (px * Z / K["fx"]) ** 2)
    return X, Z, sZ, sX
