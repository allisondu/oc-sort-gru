"""Method diagram: where the GRU plugs into OC-SORT.

    ~/anaconda3/envs/ocsort/bin/python presentation/make_method_diagram.py
      -> presentation/figures/0_method.png, presentation/figures_poster/0_method.{png,pdf}
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "Helvetica"
INK, MUTED, LINE = "#111827", "#52514E", "#9CA3AF"
GRU, KF, NEUTRAL = "#EB6834", "#9CA3AF", "#F3F4F6"
ROOT = Path(__file__).resolve().parent


def box(ax, x, y, w, h, title, sub=None, fc=NEUTRAL, ec=LINE, tc=INK, lw=1.5, ts=15, ss=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ty = y + h / 2 + (0.14 if sub else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=ts, fontweight="bold", color=tc)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.22, sub, ha="center", va="center", fontsize=ss, color=tc if tc != INK else MUTED,
                linespacing=1.3)


def arrow(ax, a, b, color=INK, lw=1.8, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=16, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def draw(poster):
    fig, ax = plt.subplots(figsize=(13.33, 6.4 if not poster else 6.0))
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    if not poster:
        fig.text(0.03, 0.96, "Method: a learned GRU replaces the Kalman prediction in OC-SORT's first association step",
                 fontsize=19, fontweight="bold", va="top")
    top = 4.35
    # main pipeline
    box(ax, 0.25, top, 1.9, 1.05, "Video frame t")
    box(ax, 2.6, top, 2.0, 1.05, "YOLOX detector", "boxes + scores")
    box(ax, 7.55, top, 2.6, 1.05, "1st association", "IoU + direction (OCM)\nHungarian matching")
    box(ax, 10.5, top, 2.75, 1.05, "OCR + track update", "2nd round on last obs.\nKalman update, new tracks",
        ts=14, ss=10.5)
    arrow(ax, (2.15, top + 0.52), (2.6, top + 0.52))
    arrow(ax, (4.6, top + 0.52), (7.55, top + 0.52))
    ax.text(6.08, top + 0.68, "detections", ha="center", fontsize=11.5, color=MUTED)
    arrow(ax, (10.15, top + 0.52), (10.5, top + 0.52))

    # prediction block (what changes)
    px, pw = 4.6, 2.6
    ax.add_patch(FancyBboxPatch((px - 0.15, 0.8), pw + 0.3, 3.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec=GRU, lw=2, ls="--"))
    ax.text(px + pw / 2, 3.72, "What we change:\nbox prediction per track", ha="center", va="center",
            fontsize=12, fontweight="bold", color=GRU, linespacing=1.2)
    box(ax, px, 2.3, pw, 1.0, "GRU", "if ≥ K of last 10 frames\nobserved and seen at t−1", fc=GRU, ec=GRU,
        tc="white")
    box(ax, px, 1.0, pw, 1.0, "Kalman filter", "fallback otherwise\n(OC-SORT default)", fc="#E5E7EB")
    arrow(ax, (px + pw + 0.15, 2.8), (8.3, top), color=GRU, rad=0.2)
    arrow(ax, (px + pw + 0.15, 1.5), (9.0, top), color=KF, rad=0.3)
    ax.text(9.35, 2.6, "predicted box\nfor frame t", fontsize=11.5, color=MUTED, ha="left")

    # tracks feed back
    arrow(ax, (11.875, top), (11.875, 0.4), color=LINE, style="-")
    ax.plot([11.875, px + pw / 2], [0.4, 0.4], color=LINE, lw=1.8)
    arrow(ax, (px + pw / 2, 0.4), (px + pw / 2, 0.8), color=LINE)
    ax.text(9.4, 0.52, "each track's last 10 observed boxes", ha="center", fontsize=11.5, color=MUTED)

    # GRU detail (left)
    gx = 0.25
    ax.text(gx, 3.68, "GRU motion model", fontsize=14, fontweight="bold", color=INK)
    steps = [("Input", "10 past boxes of one track\n(Δ centre, log size ratio,\nobserved mask)"),
             ("GRU", "1 layer, 64 hidden units\n(~13k parameters)"),
             ("Output", "next box as an offset\nfrom the last observed box")]
    for i, (t, d) in enumerate(steps):
        y = 2.75 - i * 1.0
        box(ax, gx, y, 1.05, 0.72, t, fc=GRU if t == "GRU" else NEUTRAL, ec=GRU if t == "GRU" else LINE,
            tc="white" if t == "GRU" else INK, ts=12.5)
        ax.text(gx + 1.2, y + 0.36, d, va="center", fontsize=10.5, color=MUTED, linespacing=1.25)
        if i < 2:
            arrow(ax, (gx + 0.52, y), (gx + 0.52, y - 0.28))
    ax.text(gx, 0.05, "Trained on DanceTrack train ground truth (35 sequences),\nwith detector-like box jitter; "
            "Smooth-L1 loss.", fontsize=10.5, color=MUTED, linespacing=1.3)
    out = ROOT / ("figures_poster" if poster else "figures")
    out.mkdir(exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.15) if poster else {}
    fig.savefig(out / "0_method.png", dpi=300 if poster else 220, facecolor="white", **kw)
    if poster:
        fig.savefig(out / "0_method.pdf", facecolor="white", **kw)
    plt.close(fig)
    print("wrote", out / "0_method.png")


draw(False)
draw(True)
