# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Range study on KITTI tracking: forward / lateral distance, relative velocity and 1-s-ahead position of tracked pedestrians,
plain YOLOv8n vs YOLOv8n-S3x (efpmot.range; definitions and results: docs/REPORT.md, section 5).

    python -B scripts/range_kitti.py select        # per fold: cue and filter noise chosen on the TRAINING sequences' GT boxes
    python -B scripts/range_kitti.py floor         # GT boxes + GT ids on the test sequences (geometry floor)
    python -B scripts/range_kitti.py pool          # per arm and seed: the two fold caches -> one 21-sequence cache tag
    python -B scripts/range_kitti.py track         # ByteTrack threshold grid on the pooled caches
    python -B scripts/range_kitti.py hota          # TrackEval Kitti2DBox, cross-fitted thresholds
    python -B scripts/range_kitti.py range         # instance tables of every arm and seed at the cross-fitted thresholds
    python -B scripts/range_kitti.py stats         # paired cluster bootstrap, tables -> outputs/range/RESULTS.md
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efpmot import paths  # noqa: E402
from efpmot.data import kitti  # noqa: E402
from efpmot.eval import trackeval_runner  # noqa: E402,F401  (module-level: TrackEval's worker processes need its numpy patch)
from efpmot.range import evaluate as RE  # noqa: E402

OUT = os.path.join(paths.repo_root(), "outputs", "range")
ARMS = {"plain": "640", "s3x": "640s3x"}
SEEDS = (0, 1)
CLASSES = ("pedestrian", "car")
METHODS = ("height", "ground", "fused")
SIGMA_A = (0.5, 1.0, 2.0, 4.0)
PX = 2.0   # box-edge noise of a 640-canvas detector box in native pixels (1242 / 640 = 1.94 native px per canvas px)


def priors(seqs, cls):
    """object height prior and camera height from the labels of the given (training) sequences"""
    typ = RE.TYPE_OF[cls]
    rows = [r for s in seqs for r in kitti.read_rows(s) if r["type"] == typ and r["trunc"] == 0]
    return float(np.mean([r["dim"][0] for r in rows])), float(np.mean([r["loc"][1] for r in rows]))


def eval_gt_boxes(seqs, cls, cfg):
    """pool the per-instance rows of GT boxes + GT ids over seqs -> (gt, matched) concatenated"""
    G, M = [], []
    for s in seqs:
        gt = RE.gt_instances(s, cls)
        est = RE.track_estimates(s, RE.gt_tracks(s, cls), cfg)
        G.append(gt)
        M.append(RE.match_instances(gt, est))
    return cat(G), cat(M)


def cat(ds):
    keys = [k for k in ds[0] if k != "all_boxes"]
    return {k: np.concatenate([d[k] for d in ds]) for k in keys}


def cmd_select(a):
    """decide the cue (height / ground / fused) and sigma_a per fold on that fold's TRAINING sequences (GT boxes, GT ids)"""
    res = {}
    for fold in kitti.FOLDS:
        tr = kitti.fold_seqs(fold, "train")
        res[fold] = {}
        for cls in CLASSES:
            obj_h, cam_h = priors(tr, cls)
            grid = {}
            for meth in METHODS:
                for sa in SIGMA_A:
                    cfg = dict(method=meth, obj_h=obj_h, cam_h=cam_h, px=PX, sigma_a=sa)
                    gt, m = eval_gt_boxes(tr, cls, cfg)
                    e = RE.errors(gt, m)
                    far = gt["Z"] >= 20
                    grid[f"{meth}|{sa}"] = dict(rel_dZ_far=float(np.nanmedian(e["rel_dZ"][far])), rel_dZ_all=float(np.nanmedian(e["rel_dZ"])),
                                                dp1_all=float(np.nanmedian(e["dp1"])), dv_all=float(np.nanmedian(e["dv"])),
                                                n_far=int(far.sum()))
            meth = min(METHODS, key=lambda mm: grid[f"{mm}|2.0"]["rel_dZ_far"])
            sa = min(SIGMA_A, key=lambda s_: grid[f"{meth}|{s_}"]["dp1_all"])
            res[fold][cls] = dict(train_seqs=tr, obj_h=obj_h, cam_h=cam_h, px=PX, method=meth, sigma_a=sa, grid=grid)
            print(f"fold {fold} {cls}: obj_h {obj_h:.3f} cam_h {cam_h:.3f} -> method {meth}, sigma_a {sa}", flush=True)
            for k, v in grid.items():
                print(f"   {k:12s} relZ>=20m {v['rel_dZ_far']:.4f} (n {v['n_far']})  relZ {v['rel_dZ_all']:.4f}  dp1 {v['dp1_all']:.3f}  dv {v['dv_all']:.3f}")
    with open(os.path.join(OUT, "select.json"), "w") as f:
        json.dump(res, f, indent=1)


def cfg_for(seq, cls):
    sel = json.load(open(os.path.join(OUT, "select.json")))
    c = sel[kitti.fold_of_test_seq(seq)][cls]
    return dict(method=c["method"], obj_h=c["obj_h"], cam_h=c["cam_h"], px=c["px"], sigma_a=c["sigma_a"])


def cmd_floor(a):
    """GT boxes + GT ids on every sequence (each with its fold's settings) -> the geometry floor table"""
    out = {}
    for cls in CLASSES:
        G, M = [], []
        for s in kitti.all_seqs():
            gt = RE.gt_instances(s, cls)
            est = RE.track_estimates(s, RE.gt_tracks(s, cls), cfg_for(s, cls))
            G.append(gt); M.append(RE.match_instances(gt, est))
        gt, m = cat(G), cat(M)
        out[cls] = RE.summary(gt, m)
        print(cls)
        for b, r in out[cls].items():
            print(f"  {b:8s} n {r['n']:5d} cov {r['coverage']:.3f}  dZ {r['dZ']:.2f} m  rel {r['rel_dZ']:.3f}  dX {r['dX']:.2f} m  "
                  f"dv {r['dv']:.2f} m/s (n {r['n_dv']})  dp1 {r['dp1']:.2f} m (n {r['n_dp1']})")
    with open(os.path.join(OUT, "floor.json"), "w") as f:
        json.dump(out, f, indent=1)


def tag(arm, seed, fold=None):
    return f"kitti_v8n_{ARMS[arm]}" + (f"fold{fold}" if fold else "") + f"_s{seed}"


def cmd_pool(a):
    """<cache>/<arm tag fold A>/kitti (11 test seqs) + <... fold B>/kitti (10) -> <cache>/<pooled tag>/kitti (21)"""
    cache = paths.require("outputs.cache")
    for arm in ARMS:
        for seed in SEEDS:
            dst = os.path.join(cache, tag(arm, seed), "kitti")
            os.makedirs(dst, exist_ok=True)
            n = 0
            for fold in kitti.FOLDS:
                src = os.path.join(cache, tag(arm, seed, fold), "kitti")
                want = kitti.fold_seqs(fold, "test")
                have = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(src, "*.npz")))
                if have != want:
                    raise SystemExit(f"{src}: expected the fold {fold} test sequences {want}, found {have}")
                for s in want:
                    shutil.copy2(os.path.join(src, s + ".npz"), os.path.join(dst, s + ".npz"))
                    n += 1
            print("pooled", tag(arm, seed), n, "sequences", flush=True)


def cmd_track(a):
    from efpmot.track.runner import sweep
    for arm in ARMS:
        for seed in SEEDS:
            sweep("kitti", tag(arm, seed), trackers=("bytetrack",), jobs=a.jobs)


def cmd_hota(a):
    from efpmot.eval.trackeval_runner import evaluate_tag
    for arm in ARMS:
        for seed in SEEDS:
            evaluate_tag("kitti", tag(arm, seed), trackers=("bytetrack",), classes=list(CLASSES))
    thr = cross_fit()
    with open(os.path.join(OUT, "thresholds.json"), "w") as f:
        json.dump(thr, f, indent=1)


def load_detailed(t, cls):
    """{thr: X [21, 4, 19]} in sorted sequence order from <results>/kitti_eval/all/<tag>__bytetrack_t<thr>/<cls>_detailed.csv"""
    from efpmot.eval.protocol import GRID, hota, read_detailed
    root = os.path.join(paths.require("outputs.results"), "kitti_eval", "all")
    d = {}
    for th in GRID["bytetrack"]:
        r = read_detailed(os.path.join(root, f"{t}__bytetrack_t{th}", f"{cls}_detailed.csv"))
        if r is None:
            raise SystemExit(f"missing TrackEval output for {t} thr {th} {cls}")
        seqs, X, comb = r
        assert abs(float(hota(X.sum(0))) - comb) < 1e-6, (t, th, cls)
        order = {q: i for i, q in enumerate(seqs)}
        d[th] = X[[order[q] for q in kitti.all_seqs()]]
    return d


def cross_fit():
    """leave-one-sequence-out threshold per run and class (efpmot.eval.protocol rule 'cross'); also the pooled HOTA"""
    from efpmot.eval.protocol import apply_rule, hota
    out = {}
    for arm in ARMS:
        for seed in SEEDS:
            t = tag(arm, seed)
            out[t] = {}
            for cls in CLASSES:
                d = load_detailed(t, cls)
                X, chosen = apply_rule(d, "cross", np.arange(21))
                out[t][cls] = dict(thr=dict(zip(kitti.all_seqs(), chosen)), hota_cross=float(hota(X.sum(0))),
                                   hota_by_thr={th: float(hota(v.sum(0))) for th, v in d.items()})
                print(f"{t} {cls}: cross-fitted HOTA {out[t][cls]['hota_cross']:.2f}, thresholds {sorted(set(chosen))}", flush=True)
    return out


def read_kitti_tracks(path, n_frames, cls):
    """KITTI-format tracker file -> per frame [M, 7] (x1, y1, x2, y2, id, score, 0) of one class"""
    out = [[] for _ in range(n_frames)]
    if os.path.isfile(path):
        for line in open(path):
            p = line.split()
            if p[2] == cls:
                out[int(p[0])].append([float(v) for v in p[6:10]] + [int(p[1]), float(p[17]), 0.0])
    return [np.asarray(o, np.float32).reshape(-1, 7) for o in out]


def cmd_range(a):
    thr = json.load(open(os.path.join(OUT, "thresholds.json")))
    res_root = paths.require("outputs.results")
    tables = {}
    for cls in CLASSES:
        G = [RE.gt_instances(s, cls) for s in kitti.all_seqs()]
        gt = cat(G)
        np.savez_compressed(os.path.join(OUT, f"gt_{cls}.npz"), seq=np.concatenate([[s] * len(g["frame"]) for s, g in zip(kitti.all_seqs(), G)]),
                            **{k: gt[k] for k in gt if k != "box"}, box=gt["box"])
        for arm in ARMS:
            for seed in SEEDS:
                t = tag(arm, seed)
                M = []
                for s, g in zip(kitti.all_seqs(), G):
                    th = thr[t][cls]["thr"][s]
                    trk = read_kitti_tracks(os.path.join(res_root, "kitti_trackers", f"{t}__bytetrack_t{float(th)}", "data", s + ".txt"),
                                            len(kitti.frame_paths(s)), cls)
                    M.append(RE.match_instances(g, RE.track_estimates(s, trk, cfg_for(s, cls))))
                m = cat(M)
                np.savez_compressed(os.path.join(OUT, f"inst_{cls}_{t}.npz"), **m)
                tables[f"{cls}|{t}"] = RE.summary(gt, m)
                print(cls, t, {b: round(r["coverage"], 3) for b, r in tables[f"{cls}|{t}"].items()}, flush=True)
    with open(os.path.join(OUT, "range_tables.json"), "w") as f:
        json.dump(tables, f, indent=1)


def main():
    global SEEDS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("select", "floor", "pool", "track", "hota", "range", "stats"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="pool / track / hota / range / stats: these seeds (default 0 1; docs/REPORT.md uses 2 3 4 5)")
    a = ap.parse_args()
    SEEDS = tuple(a.seeds)
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "stats":
        from efpmot.range.stats import main as stats_main
        stats_main(OUT, seeds=SEEDS)
        return
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
