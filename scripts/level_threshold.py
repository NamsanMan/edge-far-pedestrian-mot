# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Per-level threshold: choose r (efpmot.track.levels) together with the tracker threshold, and tabulate KITTI coverage by
distance (docs/REPORT.md, section 5; its tables use the "base" columns, r = 1). P4 / P5 scores are divided by r, which gives those
levels a threshold r times lower. Post-processing only: the trained detectors are not changed.

Each arm is NAME=VAR:SEEDS, e.g. --arm plain=640:0,1,2,3 --arm v1=640s3x:0,1,2,3 --arm v2=640s3xv2:2,3,4,5. VAR is the
canvas/variant part of the run tags: KITTI training runs kitti_v8n_<VAR>fold<A|B>_s<seed>, DSEC dsec_v8n_<VAR>_s<seed>.

    python -B scripts/level_threshold.py export --data kitti --arm ...   # level caches <data>_v8n_<VAR>lv_s<seed> (7th column)
    python -B scripts/level_threshold.py scale  --data kitti --arm ...   # one cache per r in R_GRID: <...>lv<100|80|65|50>_s<seed>
    python -B scripts/level_threshold.py track  --data kitti --arm ...   # ByteTrack threshold grid on every r cache
    python -B scripts/level_threshold.py eval   --data kitti --arm ...   # TrackEval: KITTI pedestrian and car, DSEC all classes
    python -B scripts/level_threshold.py select --data kitti --arm ...   # per class, (thr, r) leave-one-sequence-out
    python -B scripts/level_threshold.py range  --arm ...                # KITTI: GT instance tables at the chosen (thr, r)
    python -B scripts/level_threshold.py stats  --arm ... --pair v2+level,plain [--pair ...]   # KITTI coverage tables

--tracker (default bytetrack) sets the tracker of the track, eval, select, range and stats steps; export and scale do not
depend on it. Each tracker uses its threshold grid of the main protocol (efpmot.eval.protocol.GRID: ByteTrack 0.2-0.9,
OC-SORT 0.5-0.9), and the files of a tracker other than ByteTrack end in _<tracker> (select_kitti_ocsort.json, ...).

KITTI needs the fold checkpoints (scripts/train.py --data kitti --split A|B) and the range study's per-fold geometry choice
(scripts/range_kitti.py select -> outputs/range/select.json). Selection: for each class and test sequence, the (threshold,
r) pair with the best pooled HOTA of the other sequences; ties go to r closer to 1, then to the threshold closer to 0.5,
then to the higher threshold. "base" = r fixed to 1 (one threshold for every level: the usual cross-fitted threshold),
"level" = r chosen as well. In --pair, NAME+level is that arm with the "level" selection. Coverage differences: paired
GT-track cluster bootstrap (B 10000, one draw for every arm); they do not include seed-to-seed variation. Writes into
--out (default outputs/levels).
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from efpmot import paths  # noqa: E402
from efpmot.eval import trackeval_runner  # noqa: E402,F401  (module-level numpy patch, also in TrackEval worker processes)
from efpmot.eval.protocol import GRID as TRK_GRID  # noqa: E402
from efpmot.track.levels import R_GRID, rescale  # noqa: E402

RT = {1.0: "100", 0.8: "80", 0.65: "65", 0.5: "50"}
KEEP_CLS = (0, 2)                      # pedestrian, car (BDD class order): the classes the selection is made for
CLASSES = ("pedestrian", "car")
NSEQ = {"kitti": 21, "dsec": 13}
HW = {"kitti": (192, 640), "dsec": (320, 416)}
B = 10000
assert tuple(RT) == R_GRID


def parse_arms(specs):
    arms = {}
    for s in specs:
        name, _, rest = s.partition("=")
        var, _, seeds = rest.partition(":")
        if not (name and var and seeds) or "+" in name:
            raise SystemExit(f"--arm wants NAME=VAR:SEED,SEED,... (no '+' in NAME), got {s!r}")
        arms[name] = (var, tuple(int(x) for x in seeds.split(",")))
    return arms


def src_tag(data, var, s):
    return f"{data}_v8n_{var}lv_s{s}"


def r_tag(data, var, s, r):
    return f"{data}_v8n_{var}lv{RT[r]}_s{s}"


def sfx(tracker):
    """file-name suffix of a tracker's selection and tables: none for ByteTrack (the default), '_<tracker>' otherwise"""
    return "" if tracker == "bytetrack" else f"_{tracker}"


def runs(arms):
    for arm, (var, seeds) in arms.items():
        for s in seeds:
            yield arm, var, s


def eval_dir(data):
    return os.path.join(paths.require("outputs.results"), f"{data}_eval", "all" if data == "kitti" else "test")


# ---- caches, tracking, TrackEval -------------------------------------------------------------------------------------------
def cmd_export(a):
    from export_dets import checkpoint_meta

    from efpmot.models import build
    from efpmot.train import export_dets
    runs_dir = a.runs_dir or paths.require("outputs.runs")
    cache = paths.require("outputs.cache")
    for arm, var, s in runs(a.arms):
        tag = src_tag(a.data, var, s)
        if len(glob.glob(os.path.join(cache, tag, a.data, "*.npz"))) == NSEQ[a.data]:
            continue
        if a.data == "kitti":
            from efpmot.data import kitti
            jobs = [(os.path.join(runs_dir, f"kitti_v8n_{var}fold{f}_s{s}", "last.pth"), kitti.fold_seqs(f, "test")) for f in kitti.FOLDS]
        else:
            from efpmot.data import dsec
            jobs = [(os.path.join(runs_dir, f"dsec_v8n_{var}_s{s}", "last.pth"), dsec.split_seqs("test"))]
        for ck, seqs in jobs:
            fam = checkpoint_meta(ck)["family"]
            export_dets(build(fam, 8, ck), tag, a.data, HW[a.data], seqs=seqs, with_level=True)
        print("exported", arm, tag, flush=True)
    print("LEVEL_EXPORT_DONE", a.data, flush=True)


def cmd_scale(a):
    cache = paths.require("outputs.cache")
    for arm, var, s in runs(a.arms):
        src = os.path.join(cache, src_tag(a.data, var, s), a.data)
        files = sorted(glob.glob(os.path.join(src, "*.npz")))
        assert len(files) == NSEQ[a.data], (src, len(files))
        for r in R_GRID:
            dst = os.path.join(cache, r_tag(a.data, var, s, r), a.data)
            if len(glob.glob(os.path.join(dst, "*.npz"))) == NSEQ[a.data]:
                continue
            os.makedirs(dst, exist_ok=True)
            for f in files:
                z = np.load(f, allow_pickle=True)
                arr = np.empty(len(z["dets"]), dtype=object)
                for i, d in enumerate(z["dets"]):
                    d = np.asarray(d, np.float32).reshape(-1, 7)
                    arr[i] = rescale(d[np.isin(d[:, 5], KEEP_CLS)], r)
                np.savez_compressed(os.path.join(dst, os.path.basename(f)), frames=z["frames"], dets=arr)
        print("scaled", arm, var, s, flush=True)
    print("LEVEL_SCALE_DONE", a.data, flush=True)


def _trk_done(data, name):
    d = os.path.join(paths.require("outputs.results"), f"{data}_trackers", name, "data")
    return os.path.isdir(d) and len(os.listdir(d)) >= NSEQ[data]


def cmd_track(a):
    from efpmot.track.runner import _run_job, tracker_name
    cfg = paths._CFG_FILE or paths.config_file()
    jobs = [(a.data, r_tag(a.data, var, s, r), a.tracker, th, None, cfg)
            for _, var, s in runs(a.arms) for r in R_GRID for th in TRK_GRID[a.tracker]
            if not _trk_done(a.data, tracker_name(r_tag(a.data, var, s, r), a.tracker, float(th)))]
    print(len(jobs), "tracker outputs to write", flush=True)
    t0 = time.time()
    if jobs:
        with ProcessPoolExecutor(a.jobs) as ex:
            for i, n in enumerate(ex.map(_run_job, jobs)):
                if i % 16 == 0 or i == len(jobs) - 1:
                    print(f"tracked {i + 1}/{len(jobs)} {n} {time.time() - t0:.0f}s", flush=True)
    print("LEVEL_TRACK_DONE", a.data, flush=True)


def cmd_eval(a):
    from efpmot.eval.trackeval_runner import evaluate
    for arm, var, s in runs(a.arms):
        names = [f"{r_tag(a.data, var, s, r)}__{a.tracker}_t{float(th)}" for r in R_GRID for th in TRK_GRID[a.tracker]]
        todo = [n for n in names if not all(os.path.isfile(os.path.join(eval_dir(a.data), n, f"{c}_detailed.csv")) for c in CLASSES)]
        if todo:
            # DSEC: all 8 BDD classes as in the published runs (TrackEval's BDD100K evaluator fails on an empty super
            # category when only pedestrian and car are evaluated); per-class results do not depend on it
            evaluate(a.data, todo, classes=list(CLASSES) if a.data == "kitti" else None)
        print("evaluated", arm, var, s, len(todo), flush=True)
    print("LEVEL_EVAL_DONE", a.data, flush=True)


# ---- selection ------------------------------------------------------------------------------------------------------------
def load_grid(data, var, s, cls, tracker="bytetrack"):
    """{(r, thr): X [S, 4, 19]} in reference sequence order, and the sequence names"""
    from efpmot.eval import protocol as P
    D, seqs = {}, None
    for r in R_GRID:
        t = r_tag(data, var, s, r)
        if data == "dsec":
            d, prob = P.load_run("dsec", t, tracker, cls, source="trackeval")
            assert not prob, (t, cls, prob)
            seqs = P.REFSEQ["dsec"]
        else:
            from efpmot.data import kitti
            seqs = kitti.all_seqs()
            d = {}
            for th in TRK_GRID[tracker]:
                rr = P.read_detailed(os.path.join(eval_dir(data), f"{t}__{tracker}_t{th}", f"{cls}_detailed.csv"))
                assert rr is not None, (t, th, cls)
                q, X, comb = rr
                assert abs(float(P.hota(X.sum(0))) - comb) < 1e-6, (t, th, cls)
                order = {n: i for i, n in enumerate(q)}
                d[th] = X[[order[n] for n in seqs]]
        for th, X in d.items():
            D[(r, th)] = X
    return D, list(seqs)


def pick_key(scores):
    """highest score; ties: r closest to 1.0, then the threshold closest to 0.5, then the higher threshold"""
    m = max(scores.values())
    c = [k for k, v in scores.items() if v >= m - 1e-9]
    return min(c, key=lambda k: (abs(k[0] - 1.0), abs(float(k[1]) - 0.5), -float(k[1])))


def cross(D):
    """leave-one-sequence-out: each sequence at the (r, thr) with the best pooled HOTA of the other sequences"""
    from efpmot.eval.protocol import hota
    tot = {k: v.sum(0) for k, v in D.items()}
    X0 = next(iter(D.values()))
    out, ch = np.empty_like(X0), []
    for i in range(X0.shape[0]):
        k = pick_key({kk: float(hota(tot[kk] - D[kk][i])) for kk in D})
        out[i] = D[k][i]
        ch.append([k[0], k[1]])
    return out, ch


def cmd_select(a):
    from efpmot.eval.protocol import hota
    res = {}
    for arm, var, s in runs(a.arms):
        res[f"{arm}|{s}"] = {}
        for cls in CLASSES:
            D, seqs = load_grid(a.data, var, s, cls, a.tracker)
            sel = {"base": cross({k: v for k, v in D.items() if k[0] == 1.0}), "level": cross(D)}
            res[f"{arm}|{s}"][cls] = {m: dict(chosen=ch, hota=float(hota(X.sum(0)))) for m, (X, ch) in sel.items()}
            res[f"{arm}|{s}"][cls]["seqs"] = seqs
            rs = [c[0] for c in sel["level"][1]]
            print(f"{a.data} {a.tracker} {arm} s{s} {cls}: HOTA base {res[f'{arm}|{s}'][cls]['base']['hota']:.2f}  level "
                  f"{res[f'{arm}|{s}'][cls]['level']['hota']:.2f}  r chosen {dict(zip(*np.unique(rs, return_counts=True)))}", flush=True)
    with open(os.path.join(a.out, f"select_{a.data}{sfx(a.tracker)}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("LEVEL_SELECT_DONE", a.data, flush=True)


# ---- KITTI instance tables and coverage -----------------------------------------------------------------------------------
def _range_job(job):
    out, arm, var, s, mode, cls, chosen, tracker = job
    import range_kitti as RK

    from efpmot.data import kitti
    from efpmot.range import evaluate as RE
    res_root = paths.require("outputs.results")
    M = []
    for q, (r, th) in zip(kitti.all_seqs(), chosen):
        g = RE.gt_instances(q, cls)
        t = r_tag("kitti", var, s, float(r))
        trk = RK.read_kitti_tracks(os.path.join(res_root, "kitti_trackers", f"{t}__{tracker}_t{float(th)}", "data", q + ".txt"),
                                   len(kitti.frame_paths(q)), cls)
        M.append(RE.match_instances(g, RE.track_estimates(q, trk, RK.cfg_for(q, cls))))
    fn = os.path.join(out, f"inst_{cls}_{arm}{'' if mode == 'base' else '+level'}_s{s}{sfx(tracker)}.npz")
    np.savez_compressed(fn, **RK.cat(M))
    return fn


def cmd_range(a):
    import range_kitti as RK

    from efpmot.data import kitti
    from efpmot.range import evaluate as RE
    for cls in CLASSES:
        G = [RE.gt_instances(q, cls) for q in kitti.all_seqs()]
        gt = RK.cat(G)
        np.savez_compressed(os.path.join(a.out, f"gt_{cls}.npz"),
                            seq=np.concatenate([[q] * len(g["frame"]) for q, g in zip(kitti.all_seqs(), G)]),
                            **{k: gt[k] for k in gt if k != "box"}, box=gt["box"])
    sel = json.load(open(os.path.join(a.out, f"select_kitti{sfx(a.tracker)}.json")))
    jobs = [(a.out, arm, var, s, mode, cls, sel[f"{arm}|{s}"][cls][mode]["chosen"], a.tracker)
            for arm, var, s in runs(a.arms) for mode in ("base", "level") for cls in CLASSES]
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, fn in enumerate(ex.map(_range_job, jobs)):
            print(f"range {i + 1}/{len(jobs)} {os.path.basename(fn)} {time.time() - t0:.0f}s", flush=True)
    print("LEVEL_RANGE_DONE", flush=True)


def kitti_boot(out, cls, files, pairs):
    """coverage per distance bin (seed mean per arm) and paired GT-track cluster bootstrap differences (one draw for all arms)"""
    from efpmot.range.evaluate import BIN_NAMES, zbin
    g = dict(np.load(os.path.join(out, f"gt_{cls}.npz"), allow_pickle=True))
    clusters = np.array([f"{q}|{i}" for q, i in zip(g["seq"], g["id"])])
    uc, cid = np.unique(clusters, return_inverse=True)
    C, nb = len(uc), len(BIN_NAMES)
    binv = zbin(g["Z"])
    N = np.zeros((C, nb))
    np.add.at(N, (cid, binv), 1)
    M = {}
    for name, fs in files.items():
        acc = np.zeros((C, nb))
        for fn in fs:
            np.add.at(acc, (cid, binv), np.load(fn)["matched"].astype(float))
        M[name] = acc / len(fs)
    rng = np.random.default_rng(0)
    W = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)]).astype(float)
    den = W @ N
    den[den == 0] = np.nan
    cov = {k: 100 * (W @ M[k]) / den for k in M}
    pt = {k: 100 * M[k].sum(0) / N.sum(0) for k in M}
    res = {"n": {name: int(N[:, k].sum()) for k, name in enumerate(BIN_NAMES)},
           "coverage": {k: dict(zip(BIN_NAMES, map(float, v))) for k, v in pt.items()}, "diff": {}}
    for x, y in pairs:
        for k, name in enumerate(BIN_NAMES):
            dd = cov[x][:, k] - cov[y][:, k]
            dd = dd[np.isfinite(dd)]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            res["diff"][f"{x} − {y}|{name}"] = (float(pt[x][k] - pt[y][k]), float(lo), float(hi))
    return res


def cmd_stats(a):
    from efpmot.range.evaluate import BIN_NAMES
    sel = json.load(open(os.path.join(a.out, f"select_kitti{sfx(a.tracker)}.json")))
    pairs = [tuple(p.split(",")) for p in a.pair]
    md = [f"# Per-level threshold on KITTI, {a.tracker} (scripts/level_threshold.py)", "",
          "Arms: " + "; ".join(f"{n} = {v}, seeds {', '.join(map(str, s))}" for n, (v, s) in a.arms.items()) + ".",
          "'+level': (threshold, r) chosen leave-one-sequence-out; without '+level': r = 1 (one threshold for every level).", "",
          "## Tracking HOTA (cross-fitted, seed mean) and the chosen r", "",
          "| arm | class | HOTA | HOTA +level | r chosen with +level (sequences, all seeds) |", "|---|---|---|---|---|"]
    for arm, (var, seeds) in a.arms.items():
        for cls in CLASSES:
            hb = np.mean([sel[f"{arm}|{s}"][cls]["base"]["hota"] for s in seeds])
            hl = np.mean([sel[f"{arm}|{s}"][cls]["level"]["hota"] for s in seeds])
            u, n = np.unique([c[0] for s in seeds for c in sel[f"{arm}|{s}"][cls]["level"]["chosen"]], return_counts=True)
            md.append(f"| {arm} | {cls} | {hb:.2f} | {hl:.2f} | " + ", ".join(f"{x:g}: {c}" for x, c in zip(u[::-1], n[::-1])) + " |")
    summary = {}
    for cls in CLASSES:
        files = {}
        for arm, (var, seeds) in a.arms.items():
            files[arm] = [os.path.join(a.out, f"inst_{cls}_{arm}_s{s}{sfx(a.tracker)}.npz") for s in seeds]
            files[arm + "+level"] = [os.path.join(a.out, f"inst_{cls}_{arm}+level_s{s}{sfx(a.tracker)}.npz") for s in seeds]
        res = kitti_boot(a.out, cls, files, pairs)
        summary[cls] = res
        md += ["", f"## {cls}: coverage by forward distance (%, seed mean)", "", "| distance | GT instances | " + " | ".join(files) + " |",
               "|---|---|" + "---|" * len(files)]
        for name in BIN_NAMES:
            md.append(f"| {name} | {res['n'][name]} | " + " | ".join(f"{res['coverage'][k][name]:.1f}" for k in files) + " |")
        if pairs:
            md += ["", f"Differences [95 % CI, GT-track cluster bootstrap, B = {B}]", "", "| comparison | " + " | ".join(BIN_NAMES) + " |",
                   "|---|" + "---|" * len(BIN_NAMES)]
            for x, y in pairs:
                md.append(f"| {x} − {y} | " + " | ".join("{:+.1f} [{:+.1f}, {:+.1f}]".format(*res["diff"][f"{x} − {y}|{name}"])
                                                       for name in BIN_NAMES) + " |")
    md += ["", "The intervals cover the sampling of ground-truth tracks, not seed-to-seed variation."]
    with open(os.path.join(a.out, f"LEVELS_KITTI{sfx(a.tracker)}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, f"levels_kitti{sfx(a.tracker)}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print("LEVEL_STATS_DONE", os.path.join(a.out, f"LEVELS_KITTI{sfx(a.tracker)}.md"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("export", "scale", "track", "eval", "select", "range", "stats"))
    ap.add_argument("--data", choices=("kitti", "dsec"), default="kitti")
    ap.add_argument("--arm", action="append", required=True, help="NAME=VAR:SEED,SEED,... (repeat for every arm)")
    ap.add_argument("--tracker", choices=tuple(TRK_GRID), default="bytetrack",
                    help="tracker of the track / eval / select / range / stats steps (default bytetrack)")
    ap.add_argument("--pair", action="append", default=[], help="stats: A,B (arm names; NAME+level for the per-level threshold selection)")
    ap.add_argument("--runs_dir", default=None, help="export: folder holding <run>/last.pth (default outputs.runs)")
    ap.add_argument("--out", default=None, help="selection and tables (default outputs/levels)")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    a.arms = parse_arms(a.arm)
    if a.cmd in ("range", "stats") and a.data != "kitti":
        ap.error(f"{a.cmd} is a KITTI step")
    a.out = a.out or os.path.join(os.path.dirname(paths.require("outputs.results")), "levels")
    os.makedirs(a.out, exist_ok=True)
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
