# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Overall framework figure of S3x-v2 (YOLOv8n + S3x trained with two training-only additions).

(a) Training: student, frozen teacher, detection loss, near-range KD loss on P4/P5 and
    P3 gradient damping. (b) Inference: student -> NMS -> tracker. (c) P3 anchor grid of
    YOLOv8n vs S3x.

Writes s3x_v2_framework.png / .svg / .pdf next to this script.
Usage (from the repo root): python docs/figures/make_framework.py [--out-dir DIR] [--check]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle,
)

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "s3x-v2-framework",
})

DPI = 200                       # PNG is 2400 px wide
T_PANEL, T_GROUP, T_MOD, T_SUB = 13.5, 12.5, 12.5, 11.5
CAP = 0.716 / 72                # Arial cap height per pt (inches)

# colours: Okabe-Ito accents, muted fills
INK = "#1F1F1F"
LINE = "#404040"
FRAME = "#9A9A9A"
GRID = "#C9CDD2"
STU_BG, STU, STU_P3 = "#F1F6FB", "#D3E4F4", "#AECDEA"
TEA_BG, TEA = "#FEF6EC", "#FBDDB9"
LOSS = "#F8D6D3"
POST = "#E8E8E8"
GT_C = "#009E73"
GRAD = "#D55E00"
KD_C = "#E69F00"
ANC = "#0072B2"
TRACK_C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]

# line styles
LW_FLOW = 1.4                   # every data-flow arrow
LW_GRAD = 1.6                   # backward (gradient) arrow, also in the legend
LW_BOX = 1.1                    # module boxes
LW_FRAME = 1.0                  # panels, groups, thumbnails
HEAD = "-|>,head_length=0.6,head_width=0.3"
HEAD_SCALE = 13
DOT_R = 0.042                   # every junction dot
DASH = (0, (4.0, 2.4))          # dashed outlines (scaled by line width)
GRAD_DASH = (0, (3.2, 2.0))

# ----------------------------------------------------------------------------- layout (inches)
W = 12.0
M = 0.16                        # inner margin of every panel
PG = 0.15                       # gap between panels
XA0, XA1 = 0.12, 11.88          # outer x of the panels
XBC = 8.05                      # right edge of (b); (c) starts at XBC + PG

# bottom row: (b) inference and (c) P3 anchor grid
YB0, YB1 = 0.50, 2.16
YC = 1.28                       # centre line of the (b) row
Y_CAP = 0.71                    # caption baseline in (b) and (c)
BOX_H = 0.84                    # Student / NMS / Tracker boxes
FR_W, FR_H, FR_DX, FR_DY = 0.92, 0.66, 0.06, 0.05   # video frame stacks (3 frames)
ST_W, ST_H = FR_W + 2 * FR_DX, FR_H + 2 * FR_DY
LEG_Y = 0.26                    # legend centre line

# panel (a): rows
YA0 = YB1 + PG
LT = YA0 + M + 0.15 + 0.28      # teacher row (frame + group padding + half box)
L5 = LT + 2.35                  # student P5 / P4 / P3 rows
L4 = L5 + 0.53
L3 = L4 + 0.53
TAG_H = 0.23
YD = L3 + 0.24                  # backward arrow of the P3 gradient damping
Y_BACK = YD + TAG_H / 2 + 0.045                 # "backward only" baseline
STU_ROW = (L4 - (L3 + 0.38 - L4), L3 + 0.38)    # backbone / neck boxes, centred on L4
Y_STU_TITLE = max(STU_ROW[1] + 0.16, Y_BACK + CAP * T_SUB + 0.15)
STU_Y = (STU_ROW[0] - 0.15, Y_STU_TITLE + CAP * T_GROUP + 0.15)
TEA_ROW = (LT - 0.28, LT + 0.28)
Y_TEA_TITLE = TEA_ROW[1] + 0.16
TEA_Y = (TEA_ROW[0] - 0.15, Y_TEA_TITLE + CAP * T_GROUP + 0.15)
YA1 = STU_Y[1] + M
H = YA1 + 0.12

# panel (a): columns
IMG_X, IMG_W, IMG_H = XA0 + M, 1.16, 0.87
XF = 1.62                       # split of the input image
GX = (1.80, 7.15)               # student and teacher groups
BB, NK, HD = (1.95, 2.89), (3.25, 4.19), (5.45, 7.00)   # backbone, neck, head column
XB4, XB5 = 7.81, 7.59           # separate P4 -> KD and P5 -> KD branches
BRIDGE = 0.055                  # half gap where the P4 branch passes the P5 line (no junction)
XL, XR = 8.16, 10.06            # loss column: detection loss and KD loss
XT = (10.36, XA1 - M)           # total loss; right edge = GT thumbnail right edge
GT_W, GT_H = 0.88, 0.64
DET_Y = (L5 - 0.24, L3 + 0.24)  # detection loss box, centred on L4
KD_Y = (TEA_ROW[0], TEA_ROW[0] + 0.90)          # KD loss and total loss boxes
Y_KD_IN4 = KD_Y[1] - 0.22       # where the P4 and P5 branches enter the KD loss box:
Y_KD_IN5 = (Y_KD_IN4 + LT) / 2  # equal spacing down to the teacher line (LT)
MASK_W, MASK_H = 1.45, 0.87
MASK_Y0 = KD_Y[1] + 0.25

LAYOUT = {}                     # drawn extents, used by --check


def mid(a, b=None):
    return sum(a) / 2 if b is None else (a + b) / 2


# ----------------------------------------------------------------------------- helpers
def rbox(ax, x0, y0, x1, y1, fc, ec=LINE, lw=LW_BOX, dashed=False, r=0.06, z=2, name=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=DASH if dashed else "solid", zorder=z))
    if name:
        LAYOUT[name] = (x0, y0, x1, y1)


def txt(ax, x, y, s, size=T_MOD, weight="normal", color=INK, ha="center", va="baseline", z=7,
        **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                   zorder=z, **kw)


def ctext(ax, x, yc, s, size=T_MOD, **kw):
    """One line whose cap height is centred on yc."""
    return txt(ax, x, yc - CAP * size / 2, s, size, **kw)


def block(ax, x, yc, lines, pitch, ha="center", color=INK):
    """Lines (text, size[, weight]) with a fixed baseline pitch, centred on yc."""
    top = yc + (CAP * lines[0][1] + pitch * (len(lines) - 1)) / 2
    for i, ln in enumerate(lines):
        s, size = ln[0], ln[1]
        weight = ln[2] if len(ln) > 2 else "normal"
        txt(ax, x, top - CAP * lines[0][1] - i * pitch, s, size, weight, color=color, ha=ha)


def width_in(fig, ax, s, size):
    t = ax.text(0, 0, s, fontsize=size)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def arrow(ax, pts, head=True, z=4):
    ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle=HEAD if head else "-",
                                 mutation_scale=HEAD_SCALE, color=LINE, lw=LW_FLOW, zorder=z,
                                 joinstyle="miter", capstyle="butt"))


def dashed_arrow(ax, pts, z=5):
    """Backward (gradient) arrow: dashed shaft, solid head."""
    (x2, y2), (x3, y3) = pts[-2], pts[-1]
    d = ((x3 - x2) ** 2 + (y3 - y2) ** 2) ** 0.5
    ux, uy = (x3 - x2) / d, (y3 - y2) / d
    shaft = list(pts[:-1]) + [(x3 - ux * 0.10, y3 - uy * 0.10)]
    xs, ys = zip(*shaft)
    ax.add_line(Line2D(xs, ys, color=GRAD, lw=LW_GRAD, ls=GRAD_DASH, zorder=z,
                       dash_capstyle="butt", solid_capstyle="butt"))
    ax.add_patch(FancyArrowPatch(path=MPath([(x3 - ux * 0.14, y3 - uy * 0.14), (x3, y3)]),
                                 arrowstyle=HEAD, mutation_scale=HEAD_SCALE, color=GRAD,
                                 lw=LW_GRAD, zorder=z))


def dot(ax, x, y, z=5):
    ax.add_patch(Circle((x, y), DOT_R, fc=LINE, ec="none", zorder=z))


def person(ax, xc, yb, h, color, z, clip=None, wf=1.0):
    """Standing-person pictogram; its bounding box is about (0.41 wf h) x h."""
    tw, aw, lw_ = 0.26 * h * wf, 0.065 * h * wf, 0.105 * h * wf
    r = 0.105 * h
    rs = h * wf
    parts = [
        Circle((xc, yb + h - r), r),
        FancyBboxPatch((xc - tw / 2, yb + 0.43 * h), tw, 0.36 * h,
                       boxstyle=f"round,pad=0,rounding_size={0.07 * h}"),
        FancyBboxPatch((xc - tw / 2 + 0.01 * rs, yb), lw_, 0.47 * h,
                       boxstyle=f"round,pad=0,rounding_size={0.045 * rs}"),
        FancyBboxPatch((xc + tw / 2 - 0.01 * rs - lw_, yb), lw_, 0.47 * h,
                       boxstyle=f"round,pad=0,rounding_size={0.045 * rs}"),
        FancyBboxPatch((xc - tw / 2 - aw - 0.008 * rs, yb + 0.47 * h), aw, 0.31 * h,
                       boxstyle=f"round,pad=0,rounding_size={0.03 * rs}"),
        FancyBboxPatch((xc + tw / 2 + 0.008 * rs, yb + 0.47 * h), aw, 0.31 * h,
                       boxstyle=f"round,pad=0,rounding_size={0.03 * rs}"),
    ]
    for p in parts:
        p.set_facecolor(color)
        p.set_edgecolor("none")
        p.set_zorder(z)
        ax.add_patch(p)
        if clip is not None:
            p.set_clip_path(clip)
    half = 0.205 * rs
    return (xc - half, yb, xc + half, yb + h)


# people in the placeholder road scene: (x centre, y bottom, height), relative to the image
SCENE_PEOPLE = [
    (0.17, 0.05, 0.52),   # near, left
    (0.85, 0.08, 0.44),   # near, right
    (0.31, 0.50, 0.12),   # far
    (0.58, 0.53, 0.10),   # far
    (0.75, 0.46, 0.15),   # mid-range
]


def scene(ax, x0, y0, w, h, z=3, dashed=False, mode="image", name=None):
    """Placeholder road scene. mode: 'image', 'gt' (faint people + GT boxes) or 'tracks'."""
    clip = Rectangle((x0, y0), w, h, transform=ax.transData)
    hz = y0 + 0.58 * h
    faint = mode == "gt"
    sky = "#F3F5F8" if faint else "#EAEFF4"
    ground = "#EEF0F2" if faint else "#DFE3E7"
    road = "#E2E5E8" if faint else "#C9CED3"
    pc = "#B9BEC4" if faint else "#5E636A"
    ax.add_patch(Rectangle((x0, y0), w, h, fc=sky, ec="none", zorder=z))
    for bx, bw, bh in [(0.02, 0.16, 0.18), (0.20, 0.10, 0.11), (0.80, 0.18, 0.15)]:
        b = Rectangle((x0 + bx * w, hz), bw * w, bh * h, fc="#ECEFF3" if faint else "#DCE2E9",
                      ec="none", zorder=z + 0.05)
        ax.add_patch(b)
        b.set_clip_path(clip)
    ax.add_patch(Rectangle((x0, y0), w, hz - y0, fc=ground, ec="none", zorder=z + 0.1))
    ax.add_patch(Polygon([(x0 + 0.30 * w, y0), (x0 + 0.70 * w, y0), (x0 + 0.53 * w, hz),
                          (x0 + 0.47 * w, hz)], closed=True, fc=road, ec="none", zorder=z + 0.2))
    for t0, t1 in [(0.05, 0.22), (0.36, 0.48), (0.60, 0.68)]:
        ax.add_line(Line2D([x0 + 0.5 * w] * 2, [y0 + t0 * (hz - y0), y0 + t1 * (hz - y0)],
                           color="white", lw=1.2, zorder=z + 0.3, solid_capstyle="butt"))
    boxes = [person(ax, x0 + rx * w, y0 + ry * h, rh * h, pc, z + 0.4, clip)
             for rx, ry, rh in SCENE_PEOPLE]
    if mode in ("gt", "tracks"):
        for k, (bx0, by0, bx1, by1) in enumerate(boxes):
            p = 0.012
            ec = GT_C if mode == "gt" else TRACK_C[k % len(TRACK_C)]
            r = Rectangle((bx0 - p, by0 - p), bx1 - bx0 + 2 * p, by1 - by0 + 2 * p, fc="none",
                          ec=ec, lw=1.1 if mode == "gt" else 1.3, zorder=z + 0.6)
            ax.add_patch(r)
            r.set_clip_path(clip)
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=LINE, lw=LW_FRAME,
                           ls=DASH if dashed else "solid", zorder=z + 0.8))
    if name:
        LAYOUT[name] = (x0, y0, x0 + w, y0 + h)


def frame_stack(ax, x0, y0, mode="image", z=3, name=None):
    """Three stacked video frames; (x0, y0) is the lower-left corner of the whole stack."""
    for k in (2, 1):
        ax.add_patch(Rectangle((x0 + k * FR_DX, y0 + k * FR_DY), FR_W, FR_H, fc="#F2F4F7",
                               ec=LINE, lw=LW_FRAME * 0.85, zorder=z - 0.3 + 0.01 * (3 - k)))
    scene(ax, x0, y0, FR_W, FR_H, z=z, mode=mode)
    if name:
        LAYOUT[name] = (x0, y0, x0 + ST_W, y0 + ST_H)


def kd_mask_inset(ax, x0, y0, w, h, z=3):
    """P4/P5 anchor grid (16 px cells): only anchors inside a GT box at least 64 px tall get KD."""
    PW, PH, S = 160.0, 96.0, 16.0
    sx, sy = w / PW, h / PH
    clip = Rectangle((x0, y0), w, h, transform=ax.transData)

    def P(px, py):
        return x0 + px * sx, y0 + py * sy

    ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="none", zorder=z))
    for gx in range(int(S), int(PW), int(S)):
        ax.add_line(Line2D([P(gx, 0)[0]] * 2, [y0, y0 + h], color=GRID, lw=0.6, zorder=z + 0.1))
    for gy in range(int(S), int(PH), int(S)):
        ax.add_line(Line2D([x0, x0 + w], [P(0, gy)[1]] * 2, color=GRID, lw=0.6, zorder=z + 0.1))
    big = (19.0, 9.0, 53.0, 87.0)      # near person, 78 px tall
    small = (99.0, 29.0, 113.0, 59.0)  # distant person, 30 px tall
    person(ax, *P(36, 10), 76 * sy, "#8A9097", z + 0.2, clip)
    person(ax, *P(106, 30), 28 * sy, "#8A9097", z + 0.2, clip)
    for bx0, by0, bx1, by1 in (big, small):
        (X0, Y0), (X1, Y1) = P(bx0, by0), P(bx1, by1)
        ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="none", ec=GT_C, lw=1.2,
                               zorder=z + 0.4))
    for i in range(int(PW / S)):
        for j in range(int(PH / S)):
            cx, cy = S / 2 + i * S, S / 2 + j * S
            X, Y = P(cx, cy)
            if big[0] < cx < big[2] and big[1] < cy < big[3]:            # KD
                ax.add_patch(Circle((X, Y), 0.032, fc=KD_C, ec="#8A5A00", lw=0.7, zorder=z + 0.6))
            elif small[0] < cx < small[2] and small[1] < cy < small[3]:  # small object: no KD
                ax.add_patch(Circle((X, Y), 0.028, fc="white", ec="#6F757C", lw=0.8,
                                    zorder=z + 0.6))
            else:                                                         # background: no KD
                ax.add_patch(Circle((X, Y), 0.013, fc="#A9AEB4", ec="none", zorder=z + 0.5))
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=LINE, lw=LW_FRAME, ls=DASH,
                           zorder=z + 0.8))
    LAYOUT["kd_mask"] = (x0, y0, x0 + w, y0 + h)


def p3_grid(ax, x0, y0, w, h, cw, ch, z=3, name=None):
    """32 x 24 px patch with a thin distant pedestrian on a grid of cw (x) by ch (y) px cells."""
    PW, PH = 32.0, 24.0
    sx, sy = w / PW, h / PH

    def P(px, py):
        return x0 + px * sx, y0 + py * sy

    ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="none", zorder=z))
    gx = cw
    while gx < PW:
        ax.add_line(Line2D([P(gx, 0)[0]] * 2, [y0, y0 + h], color=GRID, lw=0.7, zorder=z + 0.1))
        gx += cw
    gy = ch
    while gy < PH:
        ax.add_line(Line2D([x0, x0 + w], [P(0, gy)[1]] * 2, color=GRID, lw=0.7, zorder=z + 0.1))
        gy += ch
    ped = (8.6, 2.0, 16.6, 22.0)
    person(ax, *P(12.6, 2.0), 20 * sy, "#8A9097", z + 0.2, wf=0.9)
    (X0, Y0), (X1, Y1) = P(ped[0], ped[1]), P(ped[2], ped[3])
    ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="none", ec=GT_C, lw=1.2, zorder=z + 0.4))
    cx = cw / 2
    while cx < PW:
        cy = ch / 2
        while cy < PH:
            X, Y = P(cx, cy)
            if ped[0] < cx < ped[2] and ped[1] < cy < ped[3]:
                ax.add_patch(Circle((X, Y), 0.029, fc=ANC, ec="#003F63", lw=0.7, zorder=z + 0.6))
            else:
                ax.add_patch(Circle((X, Y), 0.014, fc="#A9AEB4", ec="none", zorder=z + 0.5))
            cy += ch
        cx += cw
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=LINE, lw=LW_FRAME, zorder=z + 0.8))
    if name:
        LAYOUT[name] = (x0, y0, x0 + w, y0 + h)


def legend(fig, ax, y):
    """One centred row with equal spacing: solid box, dashed box, backward arrow."""
    items = [("solid", "used at inference"), ("dashed", "training only"),
             ("grad", "backward (gradient) path")]
    sample = {"solid": 0.36, "dashed": 0.36, "grad": 0.50}   # width of each sample
    gap, sep = 0.12, 0.60                                     # sample-label, item-item
    widths = [width_in(fig, ax, label, T_SUB) for _, label in items]
    total = sum(sample[k] + gap + w for (k, _), w in zip(items, widths)) + sep * (len(items) - 1)
    x = W / 2 - total / 2
    for (kind, label), w in zip(items, widths):
        sw = sample[kind]
        if kind == "grad":
            dashed_arrow(ax, [(x + sw, y), (x, y)])
        else:
            rbox(ax, x, y - 0.09, x + sw, y + 0.09, "white", dashed=kind == "dashed", r=0.04)
        ctext(ax, x + sw + gap, y, label, T_SUB, ha="left")
        x += sw + gap + w + sep


# ----------------------------------------------------------------------------- figure
def build():
    LAYOUT.clear()
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # panel frames and titles (same inner margin M everywhere)
    rbox(ax, XA0, YA0, XA1, YA1, "none", ec=FRAME, lw=LW_FRAME, r=0.08, z=0)
    rbox(ax, XA0, YB0, XBC, YB1, "none", ec=FRAME, lw=LW_FRAME, r=0.08, z=0)
    rbox(ax, XBC + PG, YB0, XA1, YB1, "none", ec=FRAME, lw=LW_FRAME, r=0.08, z=0)
    txt(ax, XA0 + M, YA1 - 0.30, "(a) Training", T_PANEL, "bold", ha="left")
    txt(ax, XA0 + M, YB1 - 0.30, "(b) Inference", T_PANEL, "bold", ha="left")
    txt(ax, XBC + PG + M, YB1 - 0.30, "(c) P3 anchor grid", T_PANEL, "bold", ha="left")
    LAYOUT["title_baselines"] = (YB1 - 0.30, YB1 - 0.30)

    # ======================= (a) training
    # input image, split to student and teacher at its vertical centre
    yi = mid(L4, LT)
    scene(ax, IMG_X, yi - IMG_H / 2, IMG_W, IMG_H, name="input_image")
    txt(ax, IMG_X + IMG_W / 2, yi - IMG_H / 2 - 0.07 - CAP * T_SUB, "Input image", T_SUB)
    arrow(ax, [(IMG_X + IMG_W, yi), (XF, yi)], head=False)
    arrow(ax, [(XF, yi), (XF, L4), (BB[0], L4)])
    arrow(ax, [(XF, yi), (XF, LT), (BB[0], LT)])
    dot(ax, XF, yi)
    LAYOUT["split_dot_y"] = yi

    # student
    rbox(ax, GX[0], STU_Y[0], GX[1], STU_Y[1], STU_BG, ec=FRAME, lw=LW_FRAME, r=0.08, z=1)
    txt(ax, GX[0] + 0.15, Y_STU_TITLE, "Student: YOLOv8n + S3x", T_GROUP, "bold", ha="left")
    rbox(ax, BB[0], STU_ROW[0], BB[1], STU_ROW[1], STU)
    ctext(ax, mid(BB), L4, "Backbone")
    rbox(ax, NK[0], STU_ROW[0], NK[1], STU_ROW[1], STU)
    block(ax, mid(NK), L4, [("Neck", T_MOD), ("PAN-FPN", T_SUB)], pitch=0.29)
    txt(ax, mid(HD), L3 + 0.20 + 0.07, "Detect head")
    for yl, label, fc in [(L3, "P3 (stride 8y × 4x)", STU_P3),
                          (L4, "P4 (stride 16)", STU), (L5, "P5 (stride 32)", STU)]:
        rbox(ax, HD[0], yl - 0.20, HD[1], yl + 0.20, fc, r=0.05)
        ctext(ax, mid(HD), yl, label, T_SUB)
        arrow(ax, [(BB[1], yl), (NK[0], yl)])
        arrow(ax, [(NK[1], yl), (HD[0], yl)])

    # P3 gradient damping: the backward path from the P3 head into the neck is scaled by 0.25
    xt = mid(NK[1], HD[0])
    dashed_arrow(ax, [(HD[0], YD), (NK[1], YD)])
    rbox(ax, xt - 0.28, YD - TAG_H / 2, xt + 0.28, YD + TAG_H / 2, "white", ec=GRAD, lw=1.0,
         dashed=True, r=0.04, z=6)
    ctext(ax, xt, YD, "×0.25", T_SUB, color=GRAD)
    txt(ax, xt, Y_BACK, "backward only", T_SUB, color=GRAD)

    # student outputs: all levels -> detection loss; P4 and P5 class logits -> KD loss
    for yl in (L3, L4, L5):
        arrow(ax, [(HD[1], yl), (XL, yl)])
    # two separate branches; the P4 branch passes the P5 line with a gap, so they do not join
    arrow(ax, [(XB4, L4), (XB4, L5 + BRIDGE)], head=False)
    arrow(ax, [(XB4, L5 - BRIDGE), (XB4, Y_KD_IN4), (XL, Y_KD_IN4)])
    arrow(ax, [(XB5, L5), (XB5, Y_KD_IN5), (XL, Y_KD_IN5)])
    dot(ax, XB4, L4)
    dot(ax, XB5, L5)
    block(ax, XB5 - 0.07, mid(STU_Y[0], TEA_Y[1]), [("P4, P5", T_SUB), ("cls logits", T_SUB)],
          pitch=0.20, ha="right")
    LAYOUT["kd_inputs_y"] = (Y_KD_IN4, Y_KD_IN5, LT)

    # detection loss
    rbox(ax, XL, DET_Y[0], XR, DET_Y[1], LOSS, dashed=True, name="det_loss")
    block(ax, mid(XL, XR), L4, [("Detection loss", T_MOD), (r"$L_{\mathrm{det}}$", 13),
                                ("CIoU + BCE + DFL", T_SUB), ("Task-Aligned Assigner", T_SUB)],
          pitch=0.31)

    # ground truth
    gx0 = XT[1] - GT_W
    scene(ax, gx0, L3 - GT_H / 2, GT_W, GT_H, dashed=True, mode="gt", name="gt_thumb")
    txt(ax, gx0 + GT_W / 2, L3 - GT_H / 2 - 0.07 - CAP * T_SUB, "GT boxes", T_SUB)
    arrow(ax, [(gx0, L3), (XR, L3)])

    # near-range KD mask, centred on the loss column, caption above it
    xk = mid(XL, XR)
    kd_mask_inset(ax, xk - MASK_W / 2, MASK_Y0, MASK_W, MASK_H)
    cap = r"KD mask (GT $h$ ≥ 64 px)"
    yc_cap = MASK_Y0 + MASK_H + 0.08
    txt(ax, xk - width_in(fig, ax, cap, T_SUB) / 2, yc_cap, cap, T_SUB, ha="left")
    arrow(ax, [(xk, MASK_Y0), (xk, KD_Y[1])])

    # teacher (frozen): only P4/P5 class probabilities are used
    rbox(ax, GX[0], TEA_Y[0], GX[1], TEA_Y[1], TEA_BG, ec=FRAME, lw=LW_FRAME, dashed=True,
         r=0.08, z=1)
    txt(ax, GX[0] + 0.15, Y_TEA_TITLE, "Teacher: plain YOLOv8n (frozen)", T_GROUP, "bold",
        ha="left")
    for (x0, x1), label in [(BB, "Backbone"), (NK, "Neck"), (HD, "Detect head")]:
        rbox(ax, x0, TEA_ROW[0], x1, TEA_ROW[1], TEA, dashed=True)
        ctext(ax, mid(x0, x1), LT, label)
    arrow(ax, [(BB[1], LT), (NK[0], LT)])
    arrow(ax, [(NK[1], LT), (HD[0], LT)])
    arrow(ax, [(HD[1], LT), (XL, LT)])
    block(ax, mid(GX[1], XL), LT - 0.07 - (CAP * T_SUB + 0.20) / 2,
          [("P4, P5", T_SUB), ("cls prob.", T_SUB)], pitch=0.20)

    # KD loss and total loss (same top and bottom)
    rbox(ax, XL, KD_Y[0], XR, KD_Y[1], LOSS, dashed=True, name="kd_loss")
    block(ax, mid(XL, XR), mid(KD_Y), [("Near-range KD loss", T_MOD),
                                       (r"$L_{\mathrm{KD}}$ (BCE)", T_MOD)], pitch=0.34)
    rbox(ax, XT[0], KD_Y[0], XT[1], KD_Y[1], LOSS, dashed=True, name="total_loss")
    block(ax, mid(XT), mid(KD_Y),
          [(r"$L = L_{\mathrm{det}} + \lambda\,\mathrm{·}\,L_{\mathrm{KD}}$", T_MOD),
           (r"$\lambda = 1$", T_MOD)], pitch=0.34)
    arrow(ax, [(XR, mid(KD_Y)), (XT[0], mid(KD_Y))])
    arrow(ax, [(XR, L5), (mid(XT), L5), (mid(XT), KD_Y[1])])

    # ======================= (b) inference: equal gaps on one centre line
    widths = [ST_W, 1.85, 0.72, 1.78, ST_W]
    x0b, x1b = XA0 + M, XBC - M
    g = (x1b - x0b - sum(widths)) / (len(widths) - 1)
    xs = [x0b]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + g)
    frame_stack(ax, xs[0], YC - ST_H / 2, name="b_frames")
    rbox(ax, xs[1], YC - BOX_H / 2, xs[1] + widths[1], YC + BOX_H / 2, STU, name="b_student")
    block(ax, xs[1] + widths[1] / 2, YC, [("Student", T_MOD, "bold"), ("YOLOv8n + S3x", T_MOD)],
          pitch=0.29)
    rbox(ax, xs[2], YC - BOX_H / 2, xs[2] + widths[2], YC + BOX_H / 2, POST, name="b_nms")
    ctext(ax, xs[2] + widths[2] / 2, YC, "NMS")
    rbox(ax, xs[3], YC - BOX_H / 2, xs[3] + widths[3], YC + BOX_H / 2, POST, name="b_tracker")
    block(ax, xs[3] + widths[3] / 2, YC, [("Tracker", T_MOD), ("ByteTrack / OC-SORT", T_SUB)],
          pitch=0.29)
    frame_stack(ax, xs[4], YC - ST_H / 2, mode="tracks", name="b_tracks")
    for i in range(len(widths) - 1):
        arrow(ax, [(xs[i] + widths[i], YC), (xs[i + 1], YC)])
    txt(ax, xs[0] + ST_W / 2, Y_CAP, "Video frames", T_SUB)
    txt(ax, xs[4] + ST_W / 2, Y_CAP, "Tracks", T_SUB)
    LAYOUT["b_gap"] = g

    # ======================= (c) P3 anchor grid: same size, same y, captions on Y_CAP
    gh, gw = ST_H, ST_H * 4 / 3
    c0 = XBC + PG + M
    span = XA1 - M - c0
    grids = [(8.0, "YOLOv8n: 8 × 8 px"), (4.0, "S3x: 8 (y) × 4 (x) px")]
    for k, (cw, label) in enumerate(grids):
        xc = c0 + span * (2 * k + 1) / 4
        p3_grid(ax, xc - gw / 2, YC - gh / 2, gw, gh, cw, 8.0, name=f"c_grid{k}")
        txt(ax, xc, Y_CAP, label, T_SUB)

    legend(fig, ax, LEG_Y)
    return fig


def check():
    """Alignment report from the drawn coordinates."""
    d, k, t, gt = (LAYOUT[n] for n in ("det_loss", "kd_loss", "total_loss", "gt_thumb"))
    print(f"loss column x   : Detection loss {d[0]:.3f}-{d[2]:.3f} | "
          f"KD loss {k[0]:.3f}-{k[2]:.3f}")
    print(f"KD / total y    : KD loss {k[1]:.3f}-{k[3]:.3f} | total loss {t[1]:.3f}-{t[3]:.3f}")
    print(f"right edges     : total loss {t[2]:.3f} | GT thumbnail {gt[2]:.3f}")
    m = LAYOUT["kd_mask"]
    print(f"KD mask centre x: {mid(m[0], m[2]):.3f} | loss column centre {mid(d[0], d[2]):.3f}")
    y4, y5, yt = LAYOUT["kd_inputs_y"]
    print(f"KD inputs y     : P4 {y4:.3f}, P5 {y5:.3f}, teacher {yt:.3f} "
          f"(gaps {y4 - y5:.3f}, {y5 - yt:.3f})")
    names = ["b_frames", "b_student", "b_nms", "b_tracker", "b_tracks"]
    ys = ", ".join(f"{n[2:]} {mid(LAYOUT[n][1], LAYOUT[n][3]):.3f}" for n in names)
    print(f"(b) centre y    : {ys}")
    hs = ", ".join(f"{n[2:]} {LAYOUT[n][3] - LAYOUT[n][1]:.3f}" for n in names)
    print(f"(b) height      : {hs}")
    gaps = [LAYOUT[b][0] - LAYOUT[a][2] for a, b in zip(names, names[1:])]
    print("(b) gaps        : " + ", ".join(f"{g:.3f}" for g in gaps))
    g0, g1 = LAYOUT["c_grid0"], LAYOUT["c_grid1"]
    print(f"(c) grids       : {g0[2] - g0[0]:.3f} x {g0[3] - g0[1]:.3f} at y {g0[1]:.3f} | "
          f"{g1[2] - g1[0]:.3f} x {g1[3] - g1[1]:.3f} at y {g1[1]:.3f}")
    img = LAYOUT["input_image"]
    print(f"split dot y     : {LAYOUT['split_dot_y']:.3f} | input image centre "
          f"{mid(img[1], img[3]):.3f}")
    print(f"caption baseline: (b) and (c) {Y_CAP:.3f} | titles (b), (c) "
          f"{LAYOUT['title_baselines'][0]:.3f}, {LAYOUT['title_baselines'][1]:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent,
                    help="output folder (default: the folder of this script)")
    ap.add_argument("--check", action="store_true", help="print an alignment report")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = build()
    stem = args.out_dir / "s3x_v2_framework"
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    for ext in (".png", ".svg", ".pdf"):
        print(stem.with_suffix(ext))
    if args.check:
        check()


if __name__ == "__main__":
    main()
