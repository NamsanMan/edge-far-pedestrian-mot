# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""S3x-v2 (efpmot 0.3.0): S3x trained with P3 gradient damping and near-range distillation from plain YOLOv8n.

Why (docs/REPORT.md, section 5): on KITTI, S3x (v1) tracks fewer near pedestrians (0-10 m) than plain YOLOv8n. Its boxes on the
missed pedestrians are as good as plain's, but their P4 / P5 class scores are lower and rank worse. The S3x P3 level has
twice the anchors of plain YOLOv8n, so the P3 head sends a larger gradient into the backbone and neck, which the P4 and
P5 heads also read.

What (training only; the network is that of S3x):
- P3 gradient damping. A forward pre-hook on the Detect layer multiplies the gradient that the P3 head sends into the
  neck and backbone by P3_DAMPING = 0.25 while training. The P3 head's own weights still get the full gradient. It keeps
  the far-range gain of S3x and restores part of the near range.
- Near-range distillation (KD). A frozen plain YOLOv8n teacher, trained on the same data (KITTI: the same fold and
  seed), sees the same training batch. A binary cross-entropy makes the student's P4 / P5 class logits follow the
  teacher's P4 / P5 class probabilities, only at the P4 / P5 anchors whose centre lies inside a ground-truth box at least
  NEAR_KD_MIN_H = 64 canvas px tall (near pedestrians). It is added to the class loss with weight NEAR_KD_WEIGHT = 1 and
  the class loss's normalisation (the sum of target scores). P3, background and small objects get no distillation. P4
  and P5 have the same grid in plain YOLOv8n and S3x, so the anchors match one to one.
Neither component helps alone: damping alone leaves a near-range loss, distillation alone loses the far-range gain
(docs/REPORT.md, section 5).

Inference is unchanged: S3x-v2 has the same graph, parameters, FLOPs and state-dict keys as S3x, so its weights also
load into the yolov8n_s3x family, and the teacher is only needed to train.

Families (RECIPES: base family, P3 damping factor or None, near-range KD)
- yolov8n_s3x_v2: S3x-v2 = S3x + P3 gradient damping + near-range KD. Training needs a teacher (scripts/train.py --teacher).
- yolov8n_s3x_p3damp: S3x + P3 gradient damping only (ablation; the first S3x-v2 candidate).
- yolov8n_s3x_nearkd: S3x + near-range KD only (ablation).
- yolov8n_p3damp: plain YOLOv8n + P3 gradient damping (control of the damping).
- yolov8n_p3damp_nearkd: plain YOLOv8n + both, the same-recipe control of S3x-v2.

The damping factors 0.5, 0.1 and 0, the other distillation variants and the other candidates tried for the near-range
loss are listed in docs/REPORT.md (section 6, "Candidates for S3x-v2").
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from .aniso import AnisoV8Loss

P3_DAMPING = 0.25
NEAR_KD_WEIGHT = 1.0
NEAR_KD_MIN_H = 64.0   # canvas px: ground-truth height from which the P4 / P5 anchors inside the box are distilled

RECIPES = {
    "yolov8n_s3x_v2": ("yolov8n_s3x", P3_DAMPING, True),
    "yolov8n_s3x_p3damp": ("yolov8n_s3x", P3_DAMPING, False),
    "yolov8n_s3x_nearkd": ("yolov8n_s3x", None, True),
    "yolov8n_p3damp": ("yolov8n", P3_DAMPING, False),
    "yolov8n_p3damp_nearkd": ("yolov8n", P3_DAMPING, True),
}
DAMPED_FAMILIES = {f: d for f, (_, d, _) in RECIPES.items() if d is not None}
NEAR_KD_FAMILIES = tuple(f for f, (_, _, kd) in RECIPES.items() if kd)


# ------------------------------------------------------------------ P3 gradient damping
class _GradScale(torch.autograd.Function):
    """identity forward; backward multiplies the gradient by s"""

    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.s, None


def _damping_pre_hook(mod, args):
    """forward pre-hook of the Detect layer: damp the gradient of its level-0 (P3) input while training"""
    if not (mod.training and torch.is_grad_enabled()):
        return None
    x = list(args[0])
    x[0] = _GradScale.apply(x[0], mod.p3_damping)
    return (x,)


def add_p3_damping(adapter, factor: float = P3_DAMPING):
    """register P3 gradient damping on the Detect layer of a freshly built YOLOv8n adapter (plain or S3x); returns the
    adapter"""
    det = adapter.model.model[-1]
    det.p3_damping = float(factor)
    det.register_forward_pre_hook(_damping_pre_hook)
    return adapter


# ------------------------------------------------------------------ near-range distillation
def near_kd_sum(feats, teacher_feats, r: dict, nc: int, min_h: float = NEAR_KD_MIN_H) -> torch.Tensor:
    """sum, over the P4 / P5 anchors whose centre lies inside a ground-truth box at least min_h canvas px tall, of the
    binary cross-entropy between the student's class logits and the teacher's class probabilities (sigmoid of its
    logits). feats / teacher_feats: per-level raw head maps [B, 4 * reg_max + nc, H, W]; r: AnisoV8Loss.assign()."""
    gtb = r["gt_bboxes"].float()                              # [B, M, 4] xyxy canvas px; padding rows are zeros
    gth = gtb[..., 3] - gtb[..., 1]                           # [B, M]
    ctr = (r["anchor_points"] * r["st4"][:, :2]).float()      # [A, 2] anchor centres, canvas px
    sizes = [f.shape[2] * f.shape[3] for f in feats]
    kd = torch.zeros((), device=gtb.device)
    lo = sizes[0]
    for lv in (1, 2):
        hi = lo + sizes[lv]
        if tuple(teacher_feats[lv].shape[2:]) != tuple(feats[lv].shape[2:]):
            raise ValueError(f"near-range KD: teacher level {lv} grid {tuple(teacher_feats[lv].shape[2:])} != student "
                             f"{tuple(feats[lv].shape[2:])}; the teacher must be plain YOLOv8n on the same canvas")
        c = ctr[lo:hi]
        x, y = c[:, 0][None, None], c[:, 1][None, None]
        inside = (x > gtb[..., 0:1]) & (x < gtb[..., 2:3]) & (y > gtb[..., 1:2]) & (y < gtb[..., 3:4])
        m = (inside & (gth >= min_h)[..., None]).any(1)       # [B, anchors of this level]
        if bool(m.any()):
            s_ = feats[lv][:, -nc:].float().flatten(2).permute(0, 2, 1)
            t_ = teacher_feats[lv][:, -nc:].float().flatten(2).permute(0, 2, 1).sigmoid()
            kd = kd + F.binary_cross_entropy_with_logits(s_[m], t_[m], reduction="sum")
        lo = hi
    return kd


class NearKDLoss(AnisoV8Loss):
    """AnisoV8Loss plus the near-range KD term in the class loss. teacher_feats (the teacher's per-level head maps of the
    current batch) is set before each call by the adapter (add_near_kd); None = no KD, the loss equals AnisoV8Loss."""

    def __init__(self, model, tal_topk: int = 10, weight: float = NEAR_KD_WEIGHT, min_h: float = NEAR_KD_MIN_H):
        super().__init__(model, tal_topk)
        self.kd_weight, self.kd_min_h = float(weight), float(min_h)
        self.teacher_feats = None
        self.last_kd = 0.0   # KD term of the last call, normalised like the class loss (before the class gain)

    def extra_cls_loss(self, feats, r):
        if self.teacher_feats is None:
            return None
        kd = self.kd_weight * near_kd_sum(feats, self.teacher_feats, r, self.nc, self.kd_min_h)
        self.last_kd = float(kd.detach()) / float(max(r["target_scores"].sum(), 1))
        return kd


def use_aniso_loss(adapter):
    """let a plain YOLOv8n adapter train with AnisoV8Loss (equal per-axis strides; the loss then equals Ultralytics
    v8DetectionLoss, tests/test_models.py), so that the near-range KD term can be added to it"""
    if not adapter.aniso:
        det = adapter.model.model[-1]
        det.stride_xy = torch.stack([det.stride, det.stride], 1).float()   # a plain attribute: the state dict is unchanged
        adapter.aniso = True
        adapter._loss_cls = AnisoV8Loss
        adapter.crit = None
    return adapter


def add_near_kd(adapter, teacher: str, weight: float = NEAR_KD_WEIGHT, min_h: float = NEAR_KD_MIN_H):
    """attach near-range distillation to a YOLOv8n adapter (S3x or plain) before training. teacher: path of a plain
    YOLOv8n checkpoint (training last.pth or release file) trained on the same data, loaded strictly and frozen. Each
    training forward runs the teacher on the same batch (no gradient) and adds the KD term to the class loss; the loss
    items get 'kd'. The teacher is kept as adapter.teacher, outside adapter.model (not saved, not optimised)."""
    from . import build
    use_aniso_loss(adapter)
    adapter._loss_cls = functools.partial(NearKDLoss, weight=weight, min_h=min_h)
    adapter.crit = None
    t_model = build("yolov8n", adapter.ncls, teacher).model.eval()
    for p in t_model.parameters():
        p.requires_grad_(False)
    adapter.teacher = t_model
    plain_forward = adapter.train_forward

    def train_forward(x, tgt):
        if adapter.crit is None:
            adapter.crit = adapter._loss_cls(adapter.model)
        if next(t_model.parameters()).device != x.device:
            t_model.to(x.device)
        with torch.no_grad():
            adapter.crit.teacher_feats = t_model(adapter.norm(x))[1]   # eval Detect -> (decoded, per-level maps)
        try:
            loss, items, feats = plain_forward(x, tgt)
        finally:
            adapter.crit.teacher_feats = None
        items["kd"] = adapter.crit.last_kd
        return loss, items, feats

    adapter.train_forward = train_forward
    return adapter
