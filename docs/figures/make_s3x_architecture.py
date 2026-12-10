# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Simple block diagram of YOLOv8n + S3x: which layers S3x changes and where they sit.

Rows are the pyramid levels P3, P4 and P5. A layer that moves the features to another level sits
on the edge between two level bands, so the four layers S3x re-strides are the four that enter or
leave the P3 band; the fifth change is the thinner P3 Detect branch. The fill colour tells the
module type and a thick blue outline marks what S3x changes. Blocks follow the order of
Ultralytics 8.3.170 yolov8n.yaml (the indices only wire the edges and are not drawn). Strides and
scales are (y, x), as in PyTorch. Shapes were checked with a forward pass at 416 x 320.

Uses the style and drawing helpers of make_framework.py (the S3x-v2 framework figure), so the two match.
Writes s3x_architecture.png / .svg / .pdf next to this script.
Usage (from the repo root): python docs/figures/make_s3x_architecture.py [--out-dir DIR] [--check]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_framework as fw  # noqa: E402  (rcParams, colours, rbox/ctext/block/arrow/scene)
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["svg.hashsalt"] = "s3x-architecture"

T_LEVEL, T_TXT = fw.T_PANEL, fw.T_SUB
INK, LINE, FRAME = fw.INK, fw.LINE, fw.FRAME
TYPE_FC = {                     # fill by module type (light tints of the Okabe-Ito hues)
    "Conv": fw.TEA,             # orange
    "C2f": fw.STU,              # blue
    "SPPF": "#E4D7EF",          # purple
    "Upsample": "#CCECE0",      # green
    "Concat": fw.POST,          # grey
    "Detect": fw.LOSS,          # red
}
EDIT_EC, LW_EDIT = fw.ANC, 2.4  # a block S3x changes gets a thick blue outline
BAND_P3, BAND_OTHER = "#E9F1F9", "#F3F4F5"                 # level bands

# ----------------------------------------------------------------------------- layout (inches)
BW, H1, H2 = 1.04, 0.36, 0.56   # block width; one-line and two-line block heights
SW, HW = 0.60, 0.80             # stem blocks; Detect blocks
GV = GX = 0.24                  # gap between neighbouring blocks = length of every arrow
PITCH = BW + GX                 # column pitch, columns c3..c8
PITCH_TXT = 0.205               # baseline pitch inside two-line blocks

X_IMG, IMG_W = 0.14, 0.58
IMG_H = IMG_W * 320 / 416
X_B0 = X_IMG + IMG_W + GX       # left edges of the two stem blocks
X_B1 = X_B0 + SW + GX
C = {3: X_B1 + SW + GX + BW / 2}
for k in range(4, 9):
    C[k] = C[k - 1] + PITCH
C[9] = C[8] + BW / 2 + GX + HW / 2
W = C[9] + HW / 2 + 0.20

# rows from bottom to top with the height of their tallest block, so every vertical arrow is GV long
ROWS = [("P5", H1), ("G45", H1), ("P4", H1), ("G34", H2), ("P3", H1), ("G23", H2), ("TOP", H1)]
Y = {"P5": 0.72}
for (lo, h_lo), (hi, h_hi) in zip(ROWS, ROWS[1:]):
    Y[hi] = Y[lo] + h_lo / 2 + GV + h_hi / 2
H = Y["TOP"] + IMG_H / 2 + 0.12

BAND_X = (0.12, W - 0.12)
BAND_GAP = 0.025                # half of the white gap between two bands
BANDS = {                       # level: (y0, y1, fill, stride of the level)
    "P3": (Y["G34"] + BAND_GAP, Y["G23"], BAND_P3, "stride (8, 4)"),
    "P4": (Y["G45"] + BAND_GAP, Y["G34"] - BAND_GAP, BAND_OTHER, "stride (16, 16)"),
    "P5": (2 * Y["P5"] - Y["G45"], Y["G45"] - BAND_GAP, BAND_OTHER, "stride (32, 32)"),
}

# (index, type, x, row, change by S3x or None); the index only wires the edges
LAYERS = [
    (0, "Conv", X_B0 + SW / 2, "TOP", None),
    (1, "Conv", X_B1 + SW / 2, "TOP", None),
    (2, "C2f", C[3], "TOP", None),
    (3, "Conv", C[3], "G23", "stride (2, 1)"),
    (4, "C2f", C[3], "P3", None),
    (5, "Conv", C[3], "G34", "stride (2, 4)"),
    (6, "C2f", C[3], "P4", None),
    (7, "Conv", C[3], "G45", None),
    (8, "C2f", C[3], "P5", None),
    (9, "SPPF", C[4], "P5", None),
    (10, "Upsample", C[4], "G45", None),
    (11, "Concat", C[4], "P4", None),
    (12, "C2f", C[5], "P4", None),
    (13, "Upsample", C[5], "G34", "× (2, 4)"),
    (14, "Concat", C[5], "P3", None),
    (15, "C2f", C[6], "P3", None),
    (16, "Conv", C[6], "G34", "stride (2, 4)"),
    (17, "Concat", C[6], "P4", None),
    (18, "C2f", C[7], "P4", None),
    (19, "Conv", C[7], "G45", None),
    (20, "Concat", C[7], "P5", None),
    (21, "C2f", C[8], "P5", None),
]
HEADS = [("P3", "32 ch"), ("P4", None), ("P5", None)]   # Detect branch of each level

# data flow: horizontal edges leave the right side, vertical edges the top or bottom side
EDGES = [("img", 0), (0, 1), (1, 2),
         (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8),       # backbone
         (8, 9), (9, 10), (10, 11), (6, 11), (11, 12),          # top-down to P4
         (12, 13), (13, 14), (4, 14), (14, 15),                 # top-down to P3
         (15, 16), (16, 17), (12, 17), (17, 18),                # bottom-up to P4
         (18, 19), (19, 20), (9, 20), (20, 21),                 # bottom-up to P5
         (15, "P3"), (18, "P4"), (21, "P5")]                    # Detect

BOX = {}                        # name -> (x0, y0, x1, y1)
TEXT_FIT = []                   # (block, text, text width, block width) for --check


def text_w(fig, ax, s, size, weight="normal"):
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def layer_block(fig, ax, name, x, y, w, kind, change):
    lines = [(kind, T_TXT)] + ([(change, T_TXT, "bold")] if change else [])
    h = H2 if change else H1
    fw.rbox(ax, x - w / 2, y - h / 2, x + w / 2, y + h / 2, TYPE_FC[kind],
            ec=EDIT_EC if change else LINE, lw=LW_EDIT if change else fw.LW_BOX, r=0.05, z=3)
    BOX[name] = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    fw.block(ax, x, y, lines, pitch=PITCH_TXT)
    for ln in lines:
        TEXT_FIT.append((name, ln[0], text_w(fig, ax, ln[0], ln[1], ln[2] if len(ln) > 2 else "normal"), w))


def side(name, where):
    x0, y0, x1, y1 = BOX[name]
    return {"l": (x0, (y0 + y1) / 2), "r": (x1, (y0 + y1) / 2),
            "t": ((x0 + x1) / 2, y1), "b": ((x0 + x1) / 2, y0)}[where]


def connect(ax, a, b):
    ay = (BOX[a][1] + BOX[a][3]) / 2
    by = (BOX[b][1] + BOX[b][3]) / 2
    if abs(ay - by) < 1e-6:                                             # same row
        fw.arrow(ax, [side(a, "r"), side(b, "l")])
    elif by < ay:                                                       # down
        fw.arrow(ax, [side(a, "b"), side(b, "t")])
    else:                                                               # up
        fw.arrow(ax, [side(a, "t"), side(b, "b")])


def legend(fig, ax):
    """Right of the stem: the outline that marks a block S3x changes (fill colours are module types)."""
    x0 = C[4] - BW / 2
    y = Y["TOP"]
    sw, gap, label = 0.40, 0.14, "changed by S3x"
    fw.rbox(ax, x0, y - 0.11, x0 + sw, y + 0.11, "white", ec=EDIT_EC, lw=LW_EDIT, r=0.03)
    fw.ctext(ax, x0 + sw + gap, y, label, T_TXT, ha="left")
    BOX["legend"] = (x0, y - 0.12, x0 + sw + gap + text_w(fig, ax, label, T_TXT), y + 0.12)


# ----------------------------------------------------------------------------- figure
def build():
    BOX.clear()
    TEXT_FIT.clear()
    fw.LAYOUT.clear()
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # level bands with the level name and its stride at the left
    for level, (y0, y1, fc, stride) in BANDS.items():
        fw.rbox(ax, BAND_X[0], y0, BAND_X[1], y1, fc, ec=FRAME, lw=fw.LW_FRAME, r=0.07, z=0)
        fw.block(ax, 0.32, Y[level], [(level, T_LEVEL, "bold"), (stride, T_TXT)], pitch=0.235, ha="left")
        BOX[f"label {level}"] = (0.32, Y[level] - 0.2, 0.32 + text_w(fig, ax, stride, T_TXT), Y[level] + 0.2)

    # input image
    fw.scene(ax, X_IMG, Y["TOP"] - IMG_H / 2, IMG_W, IMG_H, name="input")
    BOX["img"] = (X_IMG, Y["TOP"] - IMG_H / 2, X_IMG + IMG_W, Y["TOP"] + IMG_H / 2)

    for idx, kind, x, row, change in LAYERS:
        layer_block(fig, ax, idx, x, Y[row], SW if idx in (0, 1) else BW, kind, change)
    for level, change in HEADS:
        layer_block(fig, ax, level, C[9], Y[level], HW, "Detect", change)

    for a, b in EDGES:
        connect(ax, a, b)

    legend(fig, ax)
    return fig


def check():
    """Text that does not fit its block, and every block that crosses another."""
    bad = [(n, s, round(t, 3), w) for n, s, t, w in TEXT_FIT if t > w - 0.16]
    print("text with less than 0.08 in padding per side:", bad or "none")
    tight = min((w - t) / 2 for _, _, t, w in TEXT_FIT)
    print(f"smallest side padding: {tight:.3f} in")
    names = [n for n in BOX if n != "legend"]
    hits = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = BOX[a], BOX[b]
            if A[0] < B[2] and B[0] < A[2] and A[1] < B[3] and B[1] < A[3]:
                hits.append((a, b))
    print("overlapping boxes:", hits or "none")
    lg = BOX["legend"]
    print(f"legend x {lg[0]:.2f}-{lg[2]:.2f}; band labels end at "
          f"{max(BOX[f'label {lv}'][2] for lv in BANDS):.2f}, first column starts at {C[3] - BW / 2:.2f}")
    print(f"figure {W:.2f} x {H:.2f} in; columns: " + ", ".join(f"c{k} {v:.2f}" for k, v in C.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--check", action="store_true", help="print a fit and overlap report")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = build()
    stem = args.out_dir / "s3x_architecture"
    fig.savefig(stem.with_suffix(".png"), dpi=fw.DPI, facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", metadata={"Date": None})
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)
    for ext in (".png", ".svg", ".pdf"):
        print(stem.with_suffix(ext))
    if args.check:
        check()


if __name__ == "__main__":
    main()
