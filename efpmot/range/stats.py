# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Paired cluster bootstrap of the range study (docs/REPORT.md, section 5) and the result tables.

Units: GT instances (sequence, frame, GT id) of the evaluated set, grouped into clusters = GT tracks (sequence, GT id).
Per z bin and arm (seed mean):
  coverage   share of instances matched (IoU >= 0.5) by a track
  errors     medians of |dZ| / Z, |dX|, |dv|, |dp1| over the instances matched by BOTH arms in that seed (and with the GT
             quantity defined), then the mean over seeds
The difference is S3x minus plain. Bootstrap: B resamples of whole clusters with replacement (one draw shared by both arms
and both seeds), 95 % percentile interval. Supplementary rows restrict the errors to converged tracks (>= 10 boxes so far).
"""
from __future__ import annotations

import json
import os

import numpy as np

from .evaluate import BIN_NAMES, zbin

ARMS = ("plain", "s3x")
TAGS = {"plain": "kitti_v8n_640_s{}", "s3x": "kitti_v8n_640s3x_s{}"}
SEEDS = (0, 1)
ERR = ("rel_dZ", "dX", "dv", "dp1")
LABEL = {"coverage": "coverage (%)", "rel_dZ": "forward error (% of Z)", "dX": "lateral error (m)",
         "dv": "rel. velocity error (m/s)", "dp1": "1-s-ahead position error (m)"}
B = 10000
MIN_HIST = 10


def _load(out, cls):
    g = dict(np.load(os.path.join(out, f"gt_{cls}.npz"), allow_pickle=True))
    inst = {(a, s): dict(np.load(os.path.join(out, f"inst_{cls}_{TAGS[a].format(s)}.npz"))) for a in ARMS for s in SEEDS}
    return g, inst


def _errs(g, m):
    ok = m["matched"]
    return dict(rel_dZ=np.where(ok, np.abs(m["Z"] - g["Z"]) / g["Z"], np.nan), dX=np.where(ok, np.abs(m["X"] - g["X"]), np.nan),
                dv=np.where(ok, np.hypot(m["vX"] - g["vX"], m["vZ"] - g["vZ"]), np.nan),
                dp1=np.where(ok, np.hypot(m["pX"] - g["fX"], m["pZ"] - g["fZ"]), np.nan))


def _stats(idx, binv, matched, errs, hist):
    """statistics of one (re)sample: idx = instance indices -> {bin: {metric: (plain, s3x)}}"""
    out = {}
    b = binv[idx]
    for k, name in enumerate(BIN_NAMES):
        sel = idx[b == k]
        row = {}
        cov = [np.mean([matched[(a, s)][sel].mean() for s in SEEDS]) if len(sel) else np.nan for a in ARMS]
        row["coverage"] = tuple(100 * c for c in cov)
        for key in ERR:
            for suffix, need in (("", None), ("_conv", MIN_HIST)):
                vals = {a: [] for a in ARMS}
                for s in SEEDS:
                    both = matched[("plain", s)][sel] & matched[("s3x", s)][sel]
                    if need:
                        both &= (hist[("plain", s)][sel] >= need) & (hist[("s3x", s)][sel] >= need)
                    for a in ARMS:
                        v = errs[(a, s)][key][sel][both]
                        v = v[np.isfinite(v)]
                        vals[a].append(np.median(v) if len(v) else np.nan)
                sc = 100 if key == "rel_dZ" else 1
                row[key + suffix] = tuple(sc * np.mean(vals[a]) for a in ARMS)
        out[name] = row
    return out


def bootstrap(out_dir: str, cls: str, nboot: int = B, seed: int = 0) -> dict:
    g, inst = _load(out_dir, cls)
    clusters = np.array([f"{s}|{i}" for s, i in zip(g["seq"], g["id"])])
    uc, cid = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(cid == c) for c in range(len(uc))]
    binv = zbin(g["Z"])
    matched = {k: v["matched"].astype(bool) for k, v in inst.items()}
    hist = {k: v["n_meas"] for k, v in inst.items()}
    errs = {k: _errs(g, v) for k, v in inst.items()}
    point = _stats(np.arange(len(g["Z"])), binv, matched, errs, hist)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(nboot):
        draw = rng.integers(0, len(uc), len(uc))
        idx = np.concatenate([members[c] for c in draw])
        reps.append(_stats(idx, binv, matched, errs, hist))
    res = {}
    for name in BIN_NAMES:
        res[name] = {"n": int((binv == BIN_NAMES.index(name)).sum()),
                     "tracks": int(len(np.unique(cid[binv == BIN_NAMES.index(name)])))}
        for key in point[name]:
            pa, ps = point[name][key]
            d = np.array([r[name][key][1] - r[name][key][0] for r in reps])
            d = d[np.isfinite(d)]
            lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
            res[name][key] = dict(plain=float(pa), s3x=float(ps), diff=float(ps - pa), lo=float(lo), hi=float(hi), nboot=int(len(d)))
    return res


def _fmt(v, key):
    return "n/a" if not np.isfinite(v) else (f"{v:.1f}" if key in ("coverage", "rel_dZ") else f"{v:.2f}")


def table(res: dict, keys) -> list[str]:
    lines = ["| z bin | GT instances (tracks) | metric | plain | S3x | S3x - plain [95 % CI] |", "|---|---|---|---|---|---|"]
    for name in BIN_NAMES:
        r = res[name]
        for key in keys:
            x = r[key]
            lines.append(f"| {name} | {r['n']} ({r['tracks']}) | {LABEL[key.replace('_conv', '')]}{' (converged)' if key.endswith('_conv') else ''} | "
                         f"{_fmt(x['plain'], key)} | {_fmt(x['s3x'], key)} | {_fmt(x['diff'], key)} [{_fmt(x['lo'], key)}, {_fmt(x['hi'], key)}] |")
    return lines


def hota_table(out_dir: str) -> list[str]:
    """cross-fitted ByteTrack HOTA per arm (seed mean and per seed) from thresholds.json"""
    thr = json.load(open(os.path.join(out_dir, "thresholds.json")))
    lines = ["| class | plain HOTA (seeds) | S3x HOTA (seeds) | S3x - plain |", "|---|---|---|---|"]
    for cls in ("pedestrian", "car"):
        v = {a: [thr[TAGS[a].format(s)][cls]["hota_cross"] for s in SEEDS] for a in ARMS}
        lines.append(f"| {cls} | {np.mean(v['plain']):.2f} ({', '.join(f'{x:.2f}' for x in v['plain'])}) | "
                     f"{np.mean(v['s3x']):.2f} ({', '.join(f'{x:.2f}' for x in v['s3x'])}) | {np.mean(v['s3x']) - np.mean(v['plain']):+.2f} |")
    return lines


def floor_table(out_dir: str, cls: str) -> list[str]:
    f = json.load(open(os.path.join(out_dir, "floor.json")))[cls]
    lines = ["| z bin | GT instances | forward error (% of Z) | lateral error (m) | rel. velocity error (m/s) | 1-s-ahead error (m) |",
             "|---|---|---|---|---|---|"]
    for name in BIN_NAMES:
        r = f[name]
        lines.append(f"| {name} | {r['n']} | {100 * r['rel_dZ']:.1f} | {r['dX']:.2f} | {r['dv']:.2f} | {r['dp1']:.2f} |")
    return lines


def main(out_dir: str, nboot: int = B, seeds=None):
    """bootstrap both classes and write <out_dir>/stats_<cls>.json and RESULTS.md; seeds: the seeds to average
    (default SEEDS = 0, 1; docs/REPORT.md uses 2-5)"""
    global SEEDS
    if seeds is not None:
        SEEDS = tuple(seeds)
    allres = {}
    for cls in ("pedestrian", "car"):
        allres[cls] = bootstrap(out_dir, cls, nboot)
        with open(os.path.join(out_dir, f"stats_{cls}.json"), "w") as f:
            json.dump(allres[cls], f, indent=1)
        print(cls, "done", flush=True)
    keys = ["coverage", "rel_dZ", "dX", "dv", "dp1"]
    md = ["# KITTI range study: results (generated by efpmot.range.stats)", "",
          f"Paired cluster bootstrap over GT tracks, B = {nboot}, 95 % percentile intervals; seeds {list(SEEDS)} averaged; "
          "errors on the instances matched by both arms. Definitions: docs/REPORT.md, section 5, in the repository.", "",
          "## Tracking (KITTI HOTA, ByteTrack, cross-fitted thresholds)", ""] + hota_table(out_dir)
    for cls in ("pedestrian", "car"):
        md += ["", f"## {cls}: coverage and errors by forward distance", ""] + table(allres[cls], keys)
        md += ["", f"### {cls}: errors of converged tracks (>= {MIN_HIST} boxes so far, both arms)", ""] + \
              table(allres[cls], [k + "_conv" for k in keys[1:]])
        md += ["", f"### {cls}: geometry floor (GT boxes and GT ids)", ""] + floor_table(out_dir, cls)
    with open(os.path.join(out_dir, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return allres
