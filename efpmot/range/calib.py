# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Camera intrinsics of a KITTI tracking sequence: the official calib file when present, else a fit to the labels.

KITTI labels give each object's 3D box (size, bottom-centre location in rectified camera-0 coordinates, yaw) and its 2D box in
image_02. The rectified projection of camera 2 is P2 = [[f, 0, cx, t], [0, f, cy, 0], [0, 0, 1, 0]] up to two sub-millimetre
terms, so f, cx, cy and t can be recovered by projecting the 3D boxes and matching the 2D boxes (fit_p2). The fit only recovers
a property of the camera that a deployed system knows from its own calibration; no per-object information enters the range
estimates. Checked against the official calib files (data_tracking_calib.zip) of the 21 sequences: f within -0.07 to
+0.16 %, cx within 0.75 px, cy within 0.31 px, and sequences of one image size share one calibration (camera_group).
"""
from __future__ import annotations

import os

import numpy as np

from ..data import kitti

FIT_TYPES = ("Car", "Van", "Truck", "Pedestrian", "Cyclist")
_P2: dict = {}


def box_corners(dim, loc, ry) -> np.ndarray:
    """KITTI 3D box -> [3, 8] corners in camera coordinates (dim = h, w, l; loc = bottom centre; ry = yaw about y)"""
    h, w, l = dim
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([0, 0, 0, 0, -h, -h, -h, -h], float)
    z = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    c, s = np.cos(ry), np.sin(ry)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return R @ np.stack([x, y, z]) + np.asarray(loc, float)[:, None]


def project_box(P: np.ndarray, corners: np.ndarray, hw) -> np.ndarray:
    """[3, 8] corners -> 2D box [x1, y1, x2, y2] clipped to the image (KITTI 2D boxes are clipped)"""
    p = P @ np.vstack([corners, np.ones((1, corners.shape[1]))])
    u, v = p[0] / p[2], p[1] / p[2]
    H, W = hw
    return np.array([max(u.min(), 0), max(v.min(), 0), min(u.max(), W - 1), min(v.max(), H - 1)])


def p2_matrix(f: float, cx: float, cy: float, t: float) -> np.ndarray:
    return np.array([[f, 0, cx, t], [0, f, cy, 0], [0, 0, 1, 0]], float)


def read_calib(seq: str) -> np.ndarray | None:
    """P2 [3, 4] from <kitti_tracking>/calib/<seq>.txt, or None when the file is missing"""
    fn = os.path.join(kitti.root(), "calib", seq + ".txt")
    if not os.path.isfile(fn):
        return None
    for line in open(fn):
        if line.startswith("P2"):
            return np.array([float(v) for v in line.split()[1:13]]).reshape(3, 4)
    return None


BX = 0.063   # camera 2 sits about 6 cm from camera 0 (KITTI setup); P2[0, 3] = f * BX. Fixed: the fit cannot separate it from cx


def camera_group(seq: str) -> list[str]:
    """the sequences recorded with the same camera calibration as seq: KITTI recording days differ in image size
    (2011-09-26 1242 x 375, 09-28 1224 x 370, 09-29 1238 x 374, 10-03 1241 x 376), so equal size = one calibration"""
    return [s for s in kitti.all_seqs() if kitti.seq_hw(s) == kitti.seq_hw(seq)]


def fit_p2(seqs) -> tuple[np.ndarray, dict]:
    """least-squares fit (soft-L1) of f, cx, cy to the labelled boxes of one sequence or a list of sequences with the same image
    size (objects not truncated, occlusion <= 1, depth > 3 m), t = f * BX; -> (P2, info {n, median_abs_px, p90_abs_px, f, cx, cy})"""
    from scipy.optimize import least_squares
    seqs = [seqs] if isinstance(seqs, str) else list(seqs)
    hw = kitti.seq_hw(seqs[0])
    assert all(kitti.seq_hw(s) == hw for s in seqs), seqs
    objs = [r for s in seqs for r in kitti.read_rows(s)
            if r["type"] in FIT_TYPES and r["trunc"] == 0 and r["occ"] <= 1 and r["loc"][2] > 3]
    corners = [box_corners(r["dim"], r["loc"], r["ry"]) for r in objs]
    boxes = np.array([r["box"] for r in objs])

    def res(p):
        P = p2_matrix(p[0], p[1], p[2], p[0] * BX)
        return np.concatenate([project_box(P, c, hw) - b for c, b in zip(corners, boxes)])
    sol = least_squares(res, np.array([720.0, hw[1] / 2, hw[0] / 2]), loss="soft_l1", f_scale=2.0)
    r = np.abs(res(sol.x))
    f, cx, cy = (float(v) for v in sol.x)
    return p2_matrix(f, cx, cy, f * BX), dict(n=len(objs), median_abs_px=float(np.median(r)), p90_abs_px=float(np.percentile(r, 90)),
                                              f=f, cx=cx, cy=cy)


def _fit_cache() -> str:
    from .. import paths
    return os.path.join(paths.require("outputs.derived"), "kitti_tracking", "p2_fit_groups.json")


def p2(seq: str) -> np.ndarray:
    """P2 of a sequence: the calib file when present, else fit_p2 over its camera group (cached in memory and in
    <derived>/kitti_tracking/p2_fit_groups.json, keyed by image size)"""
    if seq not in _P2:
        P = read_calib(seq)
        if P is None:
            import json
            fn = _fit_cache()
            d = json.load(open(fn)) if os.path.isfile(fn) else {}
            key = "x".join(str(v) for v in kitti.seq_hw(seq))
            if key not in d:
                grp = camera_group(seq)
                _, d[key] = fit_p2(grp)
                d[key]["seqs"] = grp
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                json.dump(d, open(fn, "w"), indent=1)
            P = p2_matrix(d[key]["f"], d[key]["cx"], d[key]["cy"], d[key]["f"] * BX)
        _P2[seq] = P
    return _P2[seq]


def intrinsics(seq: str) -> dict:
    """{fx, fy, cx, cy, bx}: bx = the x offset (m) of camera 2 in camera-0 coordinates, so camera-0 X = Xcam2 - bx"""
    P = p2(seq)
    return dict(fx=float(P[0, 0]), fy=float(P[1, 1]), cx=float(P[0, 2]), cy=float(P[1, 2]), bx=float(P[0, 3] / P[0, 0]))
