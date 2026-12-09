# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""KITTI tracking (the 21 training sequences, labels public) for training and the range study.

Layout (configs/paths.yaml data.kitti_tracking; optional faster image copy data.kitti_images = a folder of <seq>/ image folders):
  <kitti_tracking>/label_02/<seq>.txt   frame, track id, type, truncated, occluded, alpha, 2D box (left, top, right, bottom),
                                        3D size (h, w, l), 3D location (x, y, z: camera coordinates of the bottom centre, m),
                                        rotation_y
  <kitti_tracking>/image_02/<seq>/<frame:06d>.png
  <kitti_tracking>/calib/<seq>.txt      optional (the range study fits the intrinsics from the labels when it is missing)

Decisions (fixed before any KITTI training)
1. Class mapping to the 8-class heads (BDD_CLASSES order): Car, Van -> car; Pedestrian, Person_sitting -> pedestrian;
   Cyclist -> rider; Truck -> truck; Tram -> train; Misc -> no class (background); DontCare -> ignored region (decision 2).
   The official KITTI tracking evaluation (TrackEval Kitti2DBox) scores car and pedestrian with Van and Person_sitting as
   distractors (neither a hit nor a false positive), so merging them into the evaluated classes changes no score. Cyclist
   keeps its own foreground class, so a pedestrian prediction on a cyclist stays a false positive, as in the official
   evaluation, and the model is not taught that cyclists are background.
2. DontCare regions (objects too far or too unclear to label): in training their pixels are greyed out (114, the letterbox
   fill) in the frame they belong to, before augmentation, except pixels inside a labelled box of that frame, so unlabelled
   objects are never taught as background (VisDrone decision 2). Evaluation reads the images untouched; the official
   evaluator handles DontCare.
3. Splits: sequence-level 2-fold over the 21 sequences (splits/kitti_tracking_split.json, built by balanced_folds()): every
   sequence is tested once by a model that never saw it. KITTI's pedestrians sit in a few sequences (0019 alone holds 53 %),
   so the folds are chosen to balance them: of all assignments with 10 or 11 test sequences per fold (0019 in fold A), the
   one with the smallest summed relative imbalance of pedestrian boxes, pedestrian boxes at 20 m or more, pedestrian tracks,
   car boxes and frames. (The usual KITTI train / val split, used first, leaves 1,346 pedestrian boxes, about 25 people, on
   its training side: that model detected 15 % of the pedestrians closer than 10 m.) Every frame of the training sequences is
   a training item. Epochs follow the iteration budget of the other datasets (about 9,060 iterations at batch 16):
   round(9060 / (n_train // 16)) (train_epochs; efpmot.train.TRAIN_DEFAULTS).
4. A run tag carries its fold marker, e.g. kitti_v8n_640foldA_s0 or kitti_v8n_640s3xfoldB_s1 (check_tag), so a fold can
   never be trained or exported into the other fold's tag.
5. Canvas 192 x 640 (efpmot.train.TRAIN_DEFAULTS). KITTI frames are 3.3 times wider than high, so the long-side-416 canvas
   of the other datasets (128 x 416) keeps only 52k pixels, 40 to 50 % of the main canvases elsewhere (DSEC 320 x 416 =
   133k, MOT17 / BDD100K 256 x 416 = 106k); there a detector trained on the pedestrian-rich fold found almost no pedestrian
   beyond 20 m (recall at score >= 0.01: 3 to 6 % at 20-30 m, 0 % beyond). 192 x 640 holds 123k pixels, the same budget
   as those canvases.
"""
from __future__ import annotations

import glob
import json
import os
import re
import types

import cv2
import numpy as np

from .. import paths
from .common import BDD_CLASSES
from .pairs import FramePairs

KITTI2BDD = {"Car": "car", "Van": "car", "Pedestrian": "pedestrian", "Person_sitting": "pedestrian", "Cyclist": "rider",
             "Truck": "truck", "Tram": "train"}
SPLIT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits", "kitti_tracking_split.json")
FOLDS = ("A", "B")
ITER_BUDGET = 9060
FPS = 10
MAX_OBJS = 120
FOLD_RE = re.compile(r"fold([AB])(?=_|$)")
_ROWS: dict = {}
_HW: dict = {}


def root() -> str:
    return paths.require("data.kitti_tracking")


def image_root() -> str:
    return paths.first_dir(paths.get("data.kitti_images"), os.path.join(root(), "image_02"))


def all_seqs() -> list[str]:
    return [f"{i:04d}" for i in range(21)]


def check_split(split: str) -> str:
    if split not in FOLDS:
        raise ValueError(f"KITTI split must be one of {FOLDS} (the fold), got {split!r}")
    return split


def fold_seqs(fold: str, part: str) -> list[str]:
    """part: train | test (sorted sequence names of that fold)"""
    with open(SPLIT_JSON) as f:
        d = json.load(f)
    return sorted(d["folds"][check_split(fold)][part])


def fold_of_test_seq(seq: str) -> str:
    """the fold whose test part holds seq"""
    for f in FOLDS:
        if seq in fold_seqs(f, "test"):
            return f
    raise ValueError(f"unknown KITTI sequence {seq!r}")


def split_of_tag(tag: str) -> str | None:
    m = FOLD_RE.search(tag)
    return m.group(1) if m else None


def check_tag(tag: str, split: str) -> None:
    """decision 4: the run tag carries the fold marker of split; raises ValueError"""
    s = split_of_tag(tag)
    if s != check_split(split):
        raise ValueError(f"run tag {tag!r} must carry the marker fold{split} (e.g. kitti_v8n_640fold{split}_s0), found {s!r}")


def read_rows(seq: str) -> list[dict]:
    """every label line of seq as a dict (cached): frame, id, type, trunc, occ, alpha, box [4], dim (h, w, l), loc (x, y, z), ry"""
    if seq not in _ROWS:
        rows = []
        with open(os.path.join(root(), "label_02", seq + ".txt")) as f:
            for line in f:
                p = line.split()
                rows.append(dict(frame=int(p[0]), id=int(p[1]), type=p[2], trunc=int(float(p[3])), occ=int(float(p[4])),
                                 alpha=float(p[5]), box=[float(v) for v in p[6:10]], dim=[float(v) for v in p[10:13]],
                                 loc=[float(v) for v in p[13:16]], ry=float(p[16])))
        _ROWS[seq] = rows
    return _ROWS[seq]


def read_labels(seq: str) -> dict:
    """-> {frame: [[cls_bdd, x1, y1, x2, y2, track_id], ...]} for the mapped classes (decision 1)"""
    out: dict = {}
    for r in read_rows(seq):
        if r["type"] in KITTI2BDD:
            out.setdefault(r["frame"], []).append([BDD_CLASSES.index(KITTI2BDD[r["type"]])] + r["box"] + [r["id"]])
    return out


def dontcare(seq: str) -> dict:
    """-> {frame: float array [M, 4]} DontCare regions (decision 2)"""
    out: dict = {}
    for r in read_rows(seq):
        if r["type"] == "DontCare":
            out.setdefault(r["frame"], []).append(r["box"])
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


def frame_paths(seq: str) -> list[str]:
    return sorted(glob.glob(os.path.join(image_root(), seq, "*.png")))


def seq_hw(seq: str) -> tuple[int, int]:
    """native (H, W) of a sequence (KITTI sizes differ by a few pixels between recordings)"""
    if seq not in _HW:
        img = cv2.imread(frame_paths(seq)[0])
        _HW[seq] = img.shape[:2]
    return _HW[seq]


def native_hw(seq: str | None = None) -> tuple[int, int]:
    return seq_hw(seq or "0000")


def eval_seqs() -> list[str]:
    """all 21 sequences (each fold exports its own test part, view())"""
    return all_seqs()


def eval_frame_paths(seq: str) -> list[str]:
    return frame_paths(seq)


def view(split: str):
    """the export view of a fold for efpmot.train.export_dets: eval_seqs() = the fold's test sequences"""
    split = check_split(split)
    return types.SimpleNamespace(split=split, eval_seqs=lambda: fold_seqs(split, "test"), eval_frame_paths=frame_paths,
                                 native_hw=native_hw)


def gt_root() -> str:
    return os.path.join(paths.require("outputs.derived"), "kitti_tracking", "gt")


def build_gt() -> str:
    """GT folder of TrackEval's Kitti2DBox evaluator: label_02 copied from the dataset (unchanged) and the seqmaps
    evaluate_tracking.seqmap.{all, foldA, foldB} (the test part of each fold). Rewritten only when missing; returns it."""
    out = gt_root()
    lab = os.path.join(out, "label_02")
    os.makedirs(lab, exist_ok=True)
    seqs = all_seqs()
    for s in seqs:
        dst = os.path.join(lab, s + ".txt")
        if not os.path.isfile(dst):
            with open(os.path.join(root(), "label_02", s + ".txt"), "rb") as fi, open(dst, "wb") as fo:
                fo.write(fi.read())
    sets = {"all": seqs, "foldA": fold_seqs("A", "test"), "foldB": fold_seqs("B", "test")}
    for name, sel in sets.items():
        fn = os.path.join(out, "evaluate_tracking.seqmap." + name)
        if not os.path.isfile(fn):
            with open(fn, "w") as f:
                f.write("".join(f"{s} empty 000000 {len(frame_paths(s)):06d}\n" for s in sel))
    return out


def balanced_folds() -> dict:
    """decision 3: exhaustive search of the 2-fold assignment -> {A: {train, test}, B: {train, test}, counts}"""
    seqs = all_seqs()
    stats = {k: np.zeros(len(seqs)) for k in ("pedestrian", "pedestrian_20m", "pedestrian_tracks", "car", "frames")}
    for j, s in enumerate(seqs):
        rows = read_rows(s)
        ped = [r for r in rows if r["type"] == "Pedestrian"]
        stats["pedestrian"][j] = len(ped)
        stats["pedestrian_20m"][j] = sum(r["loc"][2] >= 20 for r in ped)
        stats["pedestrian_tracks"][j] = len({r["id"] for r in ped})
        stats["car"][j] = sum(r["type"] == "Car" for r in rows)
        stats["frames"][j] = len(frame_paths(s))
    anchor = seqs.index("0019")
    rest = [j for j in range(len(seqs)) if j != anchor]
    M = ((np.arange(1 << len(rest))[:, None] >> np.arange(len(rest))[None, :]) & 1).astype(np.float64)  # 1 = fold A test
    n_a = M.sum(1) + 1
    score = np.zeros(len(M))
    for v in stats.values():
        a = M @ v[rest] + v[anchor]
        score += np.abs(2 * a - v.sum()) / v.sum()
    score[(n_a < 10) | (n_a > 11)] = np.inf
    best = int(np.argmin(score))
    test_a = sorted([seqs[anchor]] + [seqs[rest[k]] for k in range(len(rest)) if M[best, k]])
    test_b = sorted(s for s in seqs if s not in test_a)
    counts = {f: {k: int(sum(v[seqs.index(s)] for s in t)) for k, v in stats.items()} for f, t in (("A", test_a), ("B", test_b))}
    return dict(folds={"A": dict(train=test_b, test=test_a), "B": dict(train=test_a, test=test_b)}, test_counts=counts,
                score=float(score[best]))


def train_epochs(n_train: int, bs: int = 16) -> int:
    """decision 3: round(ITER_BUDGET / (n_train // bs))"""
    return round(ITER_BUDGET / max(n_train // bs, 1))


class KittiPairs(FramePairs):
    """every frame of the given sequences paired with the previous frame; DontCare regions greyed out when train (decision 2)"""

    def __init__(self, seqs, size_hw=(192, 640), train=True, max_objs=MAX_OBJS):
        self.items, self.labels, self.dc = [], {}, {}
        for s in seqs:
            frames = frame_paths(s)
            if not frames:
                raise FileNotFoundError(f"no KITTI images for sequence {s} under {image_root()}")
            self.labels[s] = read_labels(s)
            self.dc[s] = dontcare(s)
            for i in range(len(frames)):
                self.items.append((s, i, frames[i], frames[max(i - 1, 0)]))
        self.size, self.train, self.max_objs = size_hw, train, max_objs

    def _load(self, seq, key, path):
        img = cv2.imread(path)
        reg = self.dc[seq].get(key)
        if not self.train or reg is None or not len(reg):
            return img
        h, w = img.shape[:2]
        mask = np.zeros((h, w), bool)
        for x1, y1, x2, y2 in reg:
            mask[max(int(y1), 0):min(int(np.ceil(y2)) + 1, h), max(int(x1), 0):min(int(np.ceil(x2)) + 1, w)] = True
        for b in self.labels[seq].get(key, []):
            mask[max(int(b[2]), 0):min(int(np.ceil(b[4])) + 1, h), max(int(b[1]), 0):min(int(np.ceil(b[3])) + 1, w)] = False
        img[mask] = 114
        return img
