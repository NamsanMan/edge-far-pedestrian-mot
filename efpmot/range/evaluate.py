# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Range evaluation on KITTI tracking: every labelled object instance (sequence, frame, GT id) of one class is matched to the
tracker output of that frame and compared with the 3D label.

Evaluated GT (the set TrackEval's Kitti2DBox keeps): type == the class (Pedestrian / Car), truncation 0, occlusion <= 2.
Matching per frame: Hungarian on IoU against all GT boxes of the class (evaluated or not), a pair counts when IoU >= 0.5.
GT motion from the labels (camera-0 coordinates of the bottom centre, 10 Hz):
  velocity  (p(t + 5) - p(t - 5)) / 1 s when the same GT id is labelled at both frames (relative to the camera)
  future    p(t + 10), when the same GT id is labelled 1 s later
Per instance: matched or not, the estimate (X, Z, vX, vZ, X and Z predicted 1 s ahead, number of boxes the track had so far).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..data import kitti
from ..data.common import iou_matrix
from . import calib, geometry, kalman

DT = 1.0 / kitti.FPS
HALF_WIN = 5        # GT velocity: central difference over +-5 frames (1 s)
HORIZON = 10        # 1 s ahead
TYPE_OF = {"pedestrian": "Pedestrian", "car": "Car"}
Z_BINS = (0.0, 10.0, 20.0, 30.0, np.inf)
BIN_NAMES = ("0-10 m", "10-20 m", "20-30 m", "30 m+")
FIELDS = ("matched", "X", "Z", "vX", "vZ", "pX", "pZ", "n_meas", "iou")


def gt_instances(seq: str, cls: str) -> dict:
    """evaluated GT instances of seq, in (frame, id) order -> dict of arrays: frame, id, box [N, 4], X, Z, vX, vZ, fX, fZ,
    h (box height px); vX.. NaN where the GT id is not labelled at the needed frames"""
    typ = TYPE_OF[cls]
    rows = [r for r in kitti.read_rows(seq) if r["type"] == typ]
    pos = {(r["frame"], r["id"]): (r["loc"][0], r["loc"][2]) for r in rows}
    ev = sorted((r for r in rows if r["trunc"] == 0 and r["occ"] <= 2), key=lambda r: (r["frame"], r["id"]))
    out = {k: [] for k in ("frame", "id", "box", "X", "Z", "vX", "vZ", "fX", "fZ", "h")}
    for r in ev:
        f, i = r["frame"], r["id"]
        a, b, c = pos.get((f - HALF_WIN, i)), pos.get((f + HALF_WIN, i)), pos.get((f + HORIZON, i))
        out["frame"].append(f); out["id"].append(i); out["box"].append(r["box"])
        out["X"].append(r["loc"][0]); out["Z"].append(r["loc"][2]); out["h"].append(r["box"][3] - r["box"][1])
        v = ((b[0] - a[0]) / (2 * HALF_WIN * DT), (b[1] - a[1]) / (2 * HALF_WIN * DT)) if a and b else (np.nan, np.nan)
        out["vX"].append(v[0]); out["vZ"].append(v[1])
        out["fX"].append(c[0] if c else np.nan); out["fZ"].append(c[1] if c else np.nan)
    d = {k: np.asarray(v, float) for k, v in out.items()}
    d["frame"], d["id"] = d["frame"].astype(int), d["id"].astype(int)
    d["box"] = d["box"].reshape(-1, 4)
    d["all_boxes"] = {}   # every GT box of the class per frame (matching uses evaluated and non-evaluated GT)
    for r in rows:
        d["all_boxes"].setdefault(r["frame"], []).append((r["id"], r["box"]))
    return d


def gt_tracks(seq: str, cls: str) -> list[np.ndarray]:
    """the GT boxes of the class as a perfect tracker output: per frame float32 [M, 7] (x1, y1, x2, y2, id, 1, class 0)"""
    typ = TYPE_OF[cls]
    n = len(kitti.frame_paths(seq))
    out = [[] for _ in range(n)]
    for r in kitti.read_rows(seq):
        if r["type"] == typ:
            out[r["frame"]].append(r["box"] + [r["id"], 1.0, 0.0])
    return [np.asarray(o, np.float32).reshape(-1, 7) for o in out]


def track_estimates(seq: str, tracks: list[np.ndarray], cfg: dict) -> dict:
    """tracker output (per frame [M, 7]: x1, y1, x2, y2, id, score, class; one class) -> {frame: (ids [M], boxes [M, 4],
    est [M, 7] = X, Z, vX, vZ, pX, pZ, n_meas)}. cfg: method, obj_h, cam_h, px, sigma_a."""
    K = calib.intrinsics(seq)
    by_id: dict = {}
    for f, r in enumerate(tracks):
        for x in r:
            by_id.setdefault(int(x[4]), []).append((f, x[:4]))
    est: dict = {}
    for tid, lst in by_id.items():
        fr = np.array([f for f, _ in lst])
        bx = np.array([b for _, b in lst], float)
        X, Z, sZ, sX = geometry.ranges(bx, K, cfg["method"], cfg["obj_h"], cfg["cam_h"], cfg["px"])
        o = kalman.filter_track(fr, X, Z, sX, sZ, DT, cfg["sigma_a"], HORIZON * DT)
        for j, f in enumerate(fr):
            e = est.setdefault(int(f), ([], [], []))
            e[0].append(tid); e[1].append(bx[j])
            e[2].append([o["X"][j], o["Z"][j], o["vX"][j], o["vZ"][j], o["pX"][j], o["pZ"][j], o["n_meas"][j]])
    return {f: (np.array(a), np.array(b).reshape(-1, 4), np.array(c, float).reshape(-1, 7)) for f, (a, b, c) in est.items()}


def match_instances(gt: dict, est: dict, iou_thr: float = 0.5) -> dict:
    """-> per evaluated GT instance (same order as gt): matched, X, Z, vX, vZ, pX, pZ, n_meas, iou"""
    n = len(gt["frame"])
    res = {k: np.full(n, np.nan) for k in FIELDS}
    res["matched"] = np.zeros(n, bool)
    res["n_meas"] = np.zeros(n, int)
    pos = {(f, i): k for k, (f, i) in enumerate(zip(gt["frame"], gt["id"]))}
    for f, items in gt["all_boxes"].items():
        if f not in est:
            continue
        ids, boxes, e = est[f]
        gid = [i for i, _ in items]
        gb = np.array([b for _, b in items], float)
        iou = iou_matrix(gb, boxes)
        r, c = linear_sum_assignment(-iou)
        for a, b in zip(r, c):
            k = pos.get((f, gid[a]))
            if k is None or iou[a, b] < iou_thr:
                continue
            res["matched"][k] = True
            res["iou"][k] = iou[a, b]
            res["X"][k], res["Z"][k], res["vX"][k], res["vZ"][k], res["pX"][k], res["pZ"][k] = e[b, :6]
            res["n_meas"][k] = int(e[b, 6])
    return res


def zbin(z: np.ndarray) -> np.ndarray:
    return np.digitize(z, Z_BINS[1:-1])


def errors(gt: dict, m: dict) -> dict:
    """per-instance errors (NaN where undefined or unmatched): dZ, rel_dZ, dX, dv (m/s), dp1 (m, 1 s ahead)"""
    ok = m["matched"]
    dZ = np.where(ok, np.abs(m["Z"] - gt["Z"]), np.nan)
    dX = np.where(ok, np.abs(m["X"] - gt["X"]), np.nan)
    dv = np.where(ok, np.hypot(m["vX"] - gt["vX"], m["vZ"] - gt["vZ"]), np.nan)
    dp = np.where(ok, np.hypot(m["pX"] - gt["fX"], m["pZ"] - gt["fZ"]), np.nan)
    return dict(dZ=dZ, rel_dZ=dZ / gt["Z"], dX=dX, dv=dv, dp1=dp)


def summary(gt: dict, m: dict, mask: np.ndarray | None = None) -> dict:
    """per z bin: n, coverage, median errors over the matched instances (mask restricts the error rows, e.g. to the
    instances matched by both arms)"""
    e = errors(gt, m)
    b = zbin(gt["Z"])
    out = {}
    for k, name in enumerate(BIN_NAMES):
        sel = b == k
        row = dict(n=int(sel.sum()), coverage=float(m["matched"][sel].mean()) if sel.any() else np.nan)
        es = sel & m["matched"] & (mask if mask is not None else True)
        for key in ("dZ", "rel_dZ", "dX", "dv", "dp1"):
            v = e[key][es]
            v = v[np.isfinite(v)]
            row[key] = float(np.median(v)) if len(v) else np.nan
            row["n_" + key] = int(len(v))
        out[name] = row
    return out
