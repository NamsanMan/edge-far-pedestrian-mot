# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Constant-velocity Kalman filter on the road plane, one per track: state [X, Z, vX, vZ] in camera coordinates, so the
velocity is the object's velocity relative to the (moving) camera. Process noise: white acceleration with standard deviation
sigma_a (m/s^2) on each axis. Measurements (X, Z) with per-frame standard deviations from efpmot.range.geometry.

filter_track() runs causally (each frame uses only the boxes up to that frame); frames without a box are predicted only.
The 1-s-ahead position is the filtered position plus 1 s times the filtered velocity (the constant-velocity forecast).
"""
from __future__ import annotations

import numpy as np

V0_SD = 5.0   # initial velocity standard deviation (m/s): unknown at the first box


def _F(dt):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    return F


def _Q(dt, sa):
    q = sa ** 2
    G = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * q
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = G
    Q[np.ix_([1, 3], [1, 3])] = G
    return Q


def filter_track(frames: np.ndarray, X: np.ndarray, Z: np.ndarray, sX: np.ndarray, sZ: np.ndarray, dt: float = 0.1,
                 sigma_a: float = 2.0, horizon_s: float = 1.0) -> dict:
    """one track: frames (increasing int), measurements per frame (NaN = no estimate on that frame) ->
    dict(frame, X, Z, vX, vZ, pX, pZ, n_meas) at every input frame; pX, pZ = position predicted horizon_s ahead"""
    out = {k: np.full(len(frames), np.nan) for k in ("X", "Z", "vX", "vZ", "pX", "pZ")}
    out["n_meas"] = np.zeros(len(frames), int)
    x = P = None
    last = None
    n = 0
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1
    for i, fr in enumerate(frames):
        has = np.isfinite(X[i]) and np.isfinite(Z[i])
        if x is not None:
            d = (fr - last) * dt
            F = _F(d)
            x = F @ x
            P = F @ P @ F.T + _Q(d, sigma_a)
            last = fr
        if has:
            z = np.array([X[i], Z[i]])
            R = np.diag([sX[i] ** 2, sZ[i] ** 2])
            if x is None:
                x = np.array([X[i], Z[i], 0.0, 0.0])
                P = np.diag([sX[i] ** 2, sZ[i] ** 2, V0_SD ** 2, V0_SD ** 2])
                last = fr
            else:
                S = H @ P @ H.T + R
                Kg = P @ H.T @ np.linalg.inv(S)
                x = x + Kg @ (z - H @ x)
                P = (np.eye(4) - Kg @ H) @ P
            n += 1
        if x is not None:
            out["X"][i], out["Z"][i], out["vX"][i], out["vZ"][i] = x
            out["pX"][i], out["pZ"][i] = x[0] + horizon_s * x[2], x[1] + horizon_s * x[3]
        out["n_meas"][i] = n
    out["frame"] = np.asarray(frames)
    return out
