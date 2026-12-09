# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 In Ho Jeung
"""Documentation map of this repository, for the Documentation section of the README.

The README is the starting point. Under it, a 2 x 2 grid sorts the other documents by what the reader wants:
the left column is for reading (results; method and evaluation), the right column for running (the released
weights; reproducing the results). The table under the figure in the README lists the same documents with links.

Writes doc_map.png (English) and doc_map_ko.png (Korean) next to this script.
Usage (from the repo root): python docs/figures/make_doc_map.py [--out-dir DIR] [--lang en|ko|all]
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

DPI = 200                       # PNG is 2000 px wide
W = 10.0                        # figure width in inches; the height follows from the content
MONO = ["Consolas", "DejaVu Sans Mono"]
SANS = {
    "en": ["Arial", "DejaVu Sans"],
    "ko": ["Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "Apple SD Gothic Neo", "DejaVu Sans"],
}
T_HUB, T_COL, T_COLD, T_TITLE, T_SUB, T_ROW, T_FILE = 12.5, 13.5, 11.5, 15.5, 11.5, 11.5, 10.5

INK = "#1F1F1F"
TEXT2 = "#404040"
LINE = "#8A9097"
BORDER = "#CDD1D6"
HUB_BG = "#F3F4F6"
# Okabe-Ito accents with muted fills, as in s3x_v2_framework.png
CARD_STYLE = {
    "results": dict(accent="#0072B2", fill="#F4F8FC", icon="bars"),
    "method": dict(accent="#009E73", fill="#F2F9F6", icon="lens"),
    "use": dict(accent="#E69F00", fill="#FEF8EF", icon="play"),
    "repro": dict(accent="#CC79A7", fill="#FBF3F8", icon="cycle"),
}
GRID = [["results", "use"], ["method", "repro"]]   # rows x columns

TEXT = {
    "en": {
        "hub": ("README.md", "this page: summary, key results, demo, installation"),
        "cols": [("Read", "to understand the results and the method"),
                 ("Run", "to use the model or reproduce the results")],
        "cards": {
            "results": ("Results", "How well S3x tracks far pedestrians", [
                ("RESULTS.md", "every tracking comparison"),
                ("DETECTORS.md", "other light detectors on DSEC"),
                ("KITTI.md", "distance, speed, 1-s-ahead position"),
                ("HITUAV.md", "people in thermal drone images"),
                ("demo/", "how the demo clips were chosen"),
            ]),
            "method": ("Method and evaluation", "Why S3x is built this way, and how it was tested", [
                ("METHOD.md", "design of S3x and prior work"),
                ("V2.md", "what S3x-v2 changes, and why"),
                ("PROTOCOL.md", "thresholds and statistical tests"),
                ("PREREGISTRATION.md", "predictions written before training"),
                ("EXPERIMENTS_LOG.md", "what else was tried, and dropped"),
            ]),
            "use": ("Use", "Run the released weights", [
                ("MODEL_CARD.md", "weights, evaluation, terms of use"),
                ("deploy/jetson/", "TensorRT engines and latency"),
                ("apps/thermal_watch/", "the Thermal Watch app"),
                ("CHANGELOG.md", "what changed in each version"),
            ]),
            "repro": ("Reproduce", "Check that you get the same numbers", [
                ("DATA.md", "getting the datasets ready"),
                ("REPRODUCE.md", "commands to rerun the results"),
                ("PORT_VERIFICATION.md", "checks against original outputs"),
            ]),
        },
    },
    "ko": {
        "hub": ("README_ko.md", "지금 읽는 문서: 요약, 주요 결과, 데모, 설치"),
        "cols": [("읽기", "결과와 방법을 이해하려면"),
                 ("실행하기", "모델을 쓰거나 결과를 재현하려면")],
        "cards": {
            "results": ("결과", "멀리 있는 보행자를 얼마나 잘 추적하는가", [
                ("RESULTS.md", "모든 추적 성능 비교"),
                ("DETECTORS.md", "다른 경량 검출기와 비교"),
                ("KITTI.md", "거리, 속도, 1초 뒤 위치 오차"),
                ("HITUAV.md", "열화상 드론 영상의 사람 검출"),
                ("demo/", "데모 영상을 고른 기준"),
            ]),
            "method": ("방법과 평가", "이렇게 설계한 이유와 검증한 방법", [
                ("METHOD.md", "S3x의 설계 근거와 선행 연구"),
                ("V2.md", "S3x-v2에서 바꾼 점과 그 이유"),
                ("PROTOCOL.md", "threshold 선택과 통계 검정"),
                ("PREREGISTRATION.md", "학습 전에 정해 둔 예측"),
                ("EXPERIMENTS_LOG.md", "시도했지만 채택하지 않은 방법"),
            ]),
            "use": ("사용", "공개한 가중치로 바로 실행하기", [
                ("MODEL_CARD.md", "가중치 사용법, 평가, 이용 조건"),
                ("deploy/jetson/", "TensorRT 엔진과 지연 시간"),
                ("apps/thermal_watch/", "Thermal Watch 실행 방법"),
                ("CHANGELOG.md", "버전별 변경 내역"),
            ]),
            "repro": ("재현", "직접 실행해 같은 수치가 나오는지 확인", [
                ("DATA.md", "데이터셋을 받고 준비하는 방법"),
                ("REPRODUCE.md", "결과를 재현하는 명령"),
                ("PORT_VERIFICATION.md", "원래 연구 코드의 출력과 대조"),
            ]),
        },
    },
}

# layout, in inches (y grows downwards)
MX, GAP_X, GAP_Y = 0.22, 0.28, 0.24
HUB_Y, HUB_H = 0.20, 0.50
BRANCH_Y, COL_Y = 0.92, 1.28
CARD_Y = 1.55
HEAD_H, ROW_H, PAD_B = 0.80, 0.285, 0.16
PAD_L, PAD_R, FN_GAP = 0.30, 0.16, 0.18
BADGE_R = 0.19


def installed(families):
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in families if f in have] or ["DejaVu Sans"]


class Canvas:
    def __init__(self, lang, height):
        self.lang = lang
        self.sans = installed(SANS[lang])
        self.mono = installed(MONO)
        self.fig = plt.figure(figsize=(W, height), dpi=DPI)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.renderer = self.fig.canvas.get_renderer()
        self.overflow = []

    def text(self, x, y, s, size, mono=False, weight="normal", color=INK, ha="left", va="center"):
        return self.ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                            family=self.mono if mono else self.sans)

    def width(self, s, size, mono=False, weight="normal"):
        t = self.text(0, 0, s, size, mono=mono, weight=weight)
        w = t.get_window_extent(self.renderer).width / DPI
        t.remove()
        return w

    def check(self, label, right, limit):
        if right > limit + 1e-6:
            self.overflow.append(f"{label}: ends at {right:.2f} in, limit {limit:.2f} in")


def card_height(n_rows):
    return HEAD_H + n_rows * ROW_H + PAD_B


def figure_height():
    rows = [max(len(TEXT["en"]["cards"][k][2]) for k in row) for row in GRID]
    return CARD_Y + sum(card_height(n) for n in rows) + GAP_Y * (len(rows) - 1) + 0.18


def draw_icon(ax, kind, cx, cy):
    white = "white"
    if kind == "bars":
        for i, h in enumerate((0.09, 0.14, 0.19)):
            ax.add_patch(Rectangle((cx - 0.095 + i * 0.07, cy + 0.095 - h), 0.05, h, color=white, lw=0))
    elif kind == "lens":
        ax.add_patch(Circle((cx - 0.025, cy - 0.025), 0.068, fill=False, ec=white, lw=2.0))
        ax.add_line(Line2D([cx + 0.025, cx + 0.088], [cy + 0.025, cy + 0.088], color=white, lw=2.6,
                           solid_capstyle="round"))
    elif kind == "play":
        ax.add_patch(Polygon([(cx - 0.05, cy - 0.095), (cx - 0.05, cy + 0.095), (cx + 0.098, cy)],
                             closed=True, color=white, lw=0))
    elif kind == "cycle":
        r = 0.088
        ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=60, theta2=350, color=white, lw=2.0))
        th = math.radians(60)
        ex, ey = cx + r * math.cos(th), cy + r * math.sin(th)
        tx, ty = math.sin(th), -math.cos(th)            # direction of travel at the start of the arc
        nx, ny = math.cos(th), math.sin(th)
        tip = (ex + tx * 0.06, ey + ty * 0.06)
        ax.add_patch(Polygon([tip, (ex + nx * 0.045, ey + ny * 0.045), (ex - nx * 0.045, ey - ny * 0.045)],
                             closed=True, color=white, lw=0))


def draw(lang, out_dir):
    txt = TEXT[lang]
    H = figure_height()
    c = Canvas(lang, H)
    ax = c.ax
    cw = (W - 2 * MX - GAP_X) / 2
    col_x = [MX, MX + cw + GAP_X]
    col_c = [x + cw / 2 for x in col_x]

    # hub: the README, where the reader starts
    name, desc = txt["hub"]
    wn = c.width(name, T_HUB, mono=True, weight="bold")
    wd = c.width(desc, T_HUB)
    hub_w = 0.30 + wn + 0.16 + wd + 0.30
    hx = W / 2 - hub_w / 2
    ax.add_patch(FancyBboxPatch((hx, HUB_Y), hub_w, HUB_H, boxstyle=f"round,pad=0,rounding_size={HUB_H / 2}",
                                fc=HUB_BG, ec=INK, lw=1.3))
    yc = HUB_Y + HUB_H / 2
    c.text(hx + 0.30, yc, name, T_HUB, mono=True, weight="bold", color=INK)
    c.text(hx + 0.30 + wn + 0.16, yc, desc, T_HUB, color=TEXT2)

    # connector: README -> both columns
    lw = 1.3
    ax.add_line(Line2D([W / 2, W / 2], [HUB_Y + HUB_H, BRANCH_Y], color=LINE, lw=lw))
    ax.add_line(Line2D([col_c[0], col_c[1]], [BRANCH_Y, BRANCH_Y], color=LINE, lw=lw))
    for x in col_c:
        ax.annotate("", xy=(x, COL_Y - 0.17), xytext=(x, BRANCH_Y),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=LINE, lw=lw,
                                    shrinkA=0, shrinkB=0))

    # column headers: read / run
    for x, (label, sub) in zip(col_c, txt["cols"]):
        wl = c.width(label, T_COL, weight="bold")
        ws = c.width(sub, T_COLD)
        x0 = x - (wl + 0.12 + ws) / 2
        c.text(x0, COL_Y, label, T_COL, weight="bold")
        c.text(x0 + wl + 0.12, COL_Y, sub, T_COLD, color=TEXT2)

    # file-name column: one width per grid column, so the rows line up across the two cards
    fn_w = []
    for j in range(2):
        names = [r[0] for row in GRID for r in txt["cards"][row[j]][2]]
        fn_w.append(max(c.width(n, T_FILE, mono=True, weight="bold") for n in names))

    y = CARD_Y
    for row in GRID:
        ch = card_height(max(len(txt["cards"][k][2]) for k in row))
        for j, key in enumerate(row):
            st = CARD_STYLE[key]
            title, sub, rows = txt["cards"][key]
            x = col_x[j]
            card = FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=0.10",
                                  fc=st["fill"], ec=BORDER, lw=1.0)
            ax.add_patch(card)
            bar = Rectangle((x, y), 0.07, ch, color=st["accent"], lw=0)
            ax.add_patch(bar)
            bar.set_clip_path(card)

            bx, by = x + PAD_L + BADGE_R - 0.02, y + 0.40
            ax.add_patch(Circle((bx, by), BADGE_R, color=st["accent"], lw=0))
            draw_icon(ax, st["icon"], bx, by)
            tx = bx + BADGE_R + 0.16
            c.text(tx, y + 0.29, title, T_TITLE, weight="bold")
            c.check(f"{lang}/{key} title", tx + c.width(title, T_TITLE, weight="bold"), x + cw - PAD_R)
            c.text(tx, y + 0.56, sub, T_SUB, color=TEXT2)
            c.check(f"{lang}/{key} subtitle", tx + c.width(sub, T_SUB), x + cw - PAD_R)

            ax.add_line(Line2D([x + PAD_L - 0.02, x + cw - PAD_R], [y + HEAD_H - 0.06] * 2, color=BORDER, lw=0.9))
            for k, (fname, what) in enumerate(rows):
                ry = y + HEAD_H + (k + 0.5) * ROW_H
                c.text(x + PAD_L, ry, fname, T_FILE, mono=True, weight="bold", color=INK)
                dx = x + PAD_L + fn_w[j] + FN_GAP
                c.text(dx, ry, what, T_ROW, color=TEXT2)
                c.check(f"{lang}/{key}/{fname}", dx + c.width(what, T_ROW), x + cw - PAD_R)
        y += ch + GAP_Y

    out = Path(out_dir) / ("doc_map.png" if lang == "en" else f"doc_map_{lang}.png")
    c.fig.savefig(out, dpi=DPI, facecolor="white", metadata={"Software": None})
    plt.close(c.fig)
    return out, c.overflow


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--lang", choices=["en", "ko", "all"], default="all")
    args = ap.parse_args()
    bad = []
    for lang in (["en", "ko"] if args.lang == "all" else [args.lang]):
        out, overflow = draw(lang, args.out_dir)
        print(f"wrote {out}")
        bad += overflow
    if bad:
        raise SystemExit("text runs past its card:\n  " + "\n  ".join(bad))


if __name__ == "__main__":
    main()
