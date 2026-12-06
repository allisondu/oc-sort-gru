"""Presentation figures (PNG) for the GRU + OC-SORT project.

    ~/anaconda3/envs/ocsort/bin/python presentation/make_figures.py   -> presentation/figures/*.png

Numbers come from gru_runs/evaluations (DanceTrack val tracking, 25 sequences; offline prediction on the
5 held-out train sequences). Seed replication (fig 7) is drawn only once gru_runs/seeds_mac has results.
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "gru_runs/evaluations"
POSTER = "--poster" in sys.argv          # poster: no built-in titles, larger text, PNG + vector PDF
OUT = Path(__file__).with_name("figures_poster" if POSTER else "figures")
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID, AXIS = "#111827", "#52514E", "#E5E7EB", "#9CA3AF"
BASE = "#9CA3AF"                          # OC-SORT / Kalman (reference, grey)
C = ["#2A78D6", "#EB6834", "#1BAF7A", "#7B5BD6"]   # fixed categorical order
STD, NOISE, GAP = C[0], C[1], C[2]
GOOD, BAD = "#2A78D6", "#EB6834"

plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 220,
    "legend.frameon": False,
})
if POSTER:
    plt.rcParams.update({"font.size": 16, "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "axes.labelsize": 16, "savefig.dpi": 300})


def title(fig, main, sub=None):
    if POSTER:                           # the poster panel carries the heading; reclaim the space
        for ax in fig.axes:
            pos = ax.get_position()
            ax.set_position([pos.x0, pos.y0, pos.width, min(0.93 - pos.y0, pos.height + (0.93 - pos.y1))])
        return
    fig.text(0.04, 0.95, main, fontsize=20, fontweight="bold", va="top")
    if sub:
        fig.text(0.04, 0.885, sub, fontsize=13, color=MUTED, va="top")


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", **({"bbox_inches": "tight", "pad_inches": 0.15} if POSTER else {}))
    if POSTER:
        fig.savefig(OUT / name.replace(".png", ".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / name)


def label_bars(ax, bars, fmt, inside=False, color=INK, size=12, pad=3):
    for b in bars:
        h = b.get_height()
        y = h if h >= 0 else h
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, y),
                    xytext=(0, pad if h >= 0 else -pad), textcoords="offset points",
                    ha="center", va="bottom" if h >= 0 else "top", fontsize=size, color=color)


# ---------------------------------------------------------------- 1. tracking results, 5 training seeds each
import json as _json
SR = _json.load(open(ROOT / "gru_runs/evaluations/seed_replication/summary.json"))
VARS = [(v, n, c) for v, n, c in (("standard", "Standard GRU", STD), ("noise", "Noise-aug. GRU", NOISE),
                                   ("partial", "Partial-history GRU", C[3]),
                                   ("partial_k10", "Partial-trained GRU,\nfull-history tracks", GAP)) if v in SR["variants"]]
PANELS = [("HOTA", "HOTA", "{:.2f}"), ("IDF1", "IDF1", "{:.2f}"), ("IDSW", "ID switches (lower is better)", "{:.0f}")]
fig, axes = plt.subplots(1, 3, figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.06, right=0.98, top=0.74, bottom=0.2, wspace=0.28)
title(fig, "Tracking on DanceTrack val, 5 training seeds per model",
      "Each dot is one trained model; bar = mean over seeds; dashed line = OC-SORT. Same detections and settings for all")
rng = np.random.default_rng(1)
for ax, (m, label, fmt) in zip(axes, PANELS):
    b = SR["ocsort"][m]
    allv = [b]
    for i, (v, name, col) in enumerate(VARS):
        s = SR["variants"][v]
        ys = [s["per_seed"][k][m] for k in sorted(s["per_seed"], key=int)]
        allv += ys
        mu, sd = s["mean"][m], s["std"][m]
        ax.bar(i, mu, color=col, alpha=0.22, width=0.62)
        ax.hlines(mu, i - 0.31, i + 0.31, color=col, lw=3)
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(ys)), ys, color=col, s=60, zorder=3, edgecolor="white", lw=1)
        ax.annotate((fmt + "\n± " + fmt).format(mu, sd), (i, max(ys)), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=11.5, fontweight="bold", linespacing=1.1)
    ax.axhline(b, color=INK, lw=1.5, ls="--")
    span = max(allv) - min(allv)
    ax.set_ylim(min(allv) - 0.25 * span, max(allv) + 0.4 * span)
    ax.set_xlim(-0.6, len(VARS) - 0.4)
    ax.set_xticks([])
    ax.set_title(label, fontsize=14, fontweight="bold", loc="left", color=INK, pad=24)
    ax.text(0, 1.0, f"OC-SORT (dashed): {fmt.format(b)}", transform=ax.transAxes, fontsize=11, color=MUTED,
            va="bottom", ha="left")
from matplotlib.patches import Patch
fig.legend([Patch(color=c) for _, _, c in VARS],
           [f"{n} ({len(SR['variants'][v]['seeds'])} seeds)" for v, n, _ in VARS], loc="lower center",
           ncol=len(VARS), fontsize=13, bbox_to_anchor=(0.5, 0.07), handlelength=1.2, columnspacing=2.5)
fig.text(0.04, 0.03, "Axes zoomed in (bars do not start at zero). Mean ± sample standard deviation over 5 training "
         "seeds; seed 0 of each model reproduces the original checkpoint exactly.", fontsize=10.5, color=MUTED)
save(fig, "1_tracking_results.png")

# ---------------------------------------------------------------- 2. offline prediction error
PRED = ["Kalman filter\n(OC-SORT)", "Repeat\nlast box", "Constant\nvelocity", "Standard\nGRU", "Noise-aug.\nGRU"]
IOU_CLEAN = [0.8118, 0.8824, 0.8809, 0.9044, 0.8873]
IOU_NOISY = [0.7977, 0.8444, 0.7778, 0.8362, 0.8663]
fig, ax = plt.subplots(figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.16)
title(fig, "The GRU predicts the next box with about half the Kalman filter's error",
      "Box error (1 − IoU with the true next-frame box), 34,048 windows from 5 held-out DanceTrack train sequences")
x = np.arange(len(PRED))
w = 0.38
b1 = ax.bar(x - w / 2, [1 - v for v in IOU_CLEAN], w, color="#2A78D6", label="Clean history (ground truth)",
            edgecolor="white", linewidth=1.5)
b2 = ax.bar(x + w / 2, [1 - v for v in IOU_NOISY], w, color="#EB6834",
            label="Noisy history (simulated detector jitter)", edgecolor="white", linewidth=1.5)
label_bars(ax, b1, "{:.3f}", size=11.5)
label_bars(ax, b2, "{:.3f}", size=11.5)
ax.set_xticks(x, PRED, fontsize=12)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Box error, 1 − IoU (lower is better)")
ax.set_ylim(0, 0.25)
ax.legend(loc="upper right", fontsize=12, ncol=2, bbox_to_anchor=(1, 1.04))
fig.text(0.04, 0.03, "Clean-trained GRU treats jitter as motion (worse than repeating the last box under noise); "
         "training with jitter fixes that at a small cost on clean input.", fontsize=10.5, color=MUTED)
save(fig, "2_offline_prediction_error.png")

# ---------------------------------------------------------------- 3. prediction across missed frames
rows = list(csv.DictReader(open(EV / "gap_aware_v1_offline/offline_by_gap.csv")))
series = {"kalman": "Kalman filter (OC-SORT)", "last_obs": "Repeat last box", "gru_gap": "Gap-aware GRU"}
avail = sorted({r["method"] for r in rows})
gap_key = next(k for k in avail if "gap" in k and "gru" in k)
series = {"kalman_win" if "kalman_win" in avail else "kalman": "Kalman filter (OC-SORT)",
          "last_obs": "Repeat last box", gap_key: "Gap-aware GRU"}
fig, ax = plt.subplots(figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.08, right=0.80, top=0.76, bottom=0.14)
title(fig, "Across missed frames, the GRU's advantage over the Kalman filter grows",
      "Mean IoU of the predicted box after 0–3 missed detections, noisy history, 5 held-out train sequences")
for (k, name), col in zip(series.items(), [BASE, "#7B5BD6", GAP]):
    pts = sorted((int(r["gap"]), float(r["micro_iou_mean"])) for r in rows
                 if r["method"] == k and r["condition"] == "noisy")
    if not pts:
        continue
    g, v = zip(*pts)
    ax.plot(g, v, "-o", color=col, lw=2.5, ms=9, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate(name, (g[-1], v[-1]), xytext=(12, 0), textcoords="offset points", va="center",
                fontsize=13, color=INK, annotation_clip=False)
    if k == gap_key:
        for gi, vi in zip(g, v):
            ax.annotate(f"{vi:.3f}", (gi, vi), xytext=(0, 10), textcoords="offset points", ha="center",
                        fontsize=11, color=INK)
ax.set_xticks([0, 1, 2, 3], ["0\n(seen last frame)", "1", "2", "3"])
ax.set_xlabel("Missed frames before the prediction")
ax.set_ylabel("Mean IoU (higher is better)")
ax.set_ylim(0.55, 0.9)
ax.grid(axis="y")
save(fig, "3_missed_frames.png")

# ---------------------------------------------------------------- 4. per-sequence change in HOTA (seed-averaged)
def _perseq(d):
    return {r["seq"].replace("dancetrack", ""): float(r["HOTA___AUC"]) * 100
            for r in csv.DictReader(open(d / "pedestrian_detailed.csv")) if r["seq"] != "COMBINED"}


_b = _perseq(EV / "tracking_standard_v1_val/trackeval_eval_baseline_ocsort")
_runs = [_perseq(p) for p in sorted((ROOT / "gru_runs/seeds_mac/partial").glob("seed*/trackeval"))]
_d = {q: [r[q] - _b[q] for r in _runs] for q in _b}
order = sorted(_d, key=lambda q: np.mean(_d[q]))
mu = np.array([np.mean(_d[q]) for q in order])
lo = np.array([min(_d[q]) for q in order])
hi = np.array([max(_d[q]) for q in order])
cols = [GOOD if l > 0 else BAD if h < 0 else "#C9CFD8" for l, h in zip(lo, hi)]
n_up, n_dn = sum(l > 0 for l in lo), sum(h < 0 for h in hi)
fig, ax = plt.subplots(figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.14)
title(fig, f"Gains are uneven across videos: {n_up} always improve, {n_dn} always get worse",
      f"Change in HOTA vs OC-SORT per DanceTrack val sequence, partial-history GRU: bar = mean of {len(_runs)} seeds, "
      "whisker = min–max over seeds")
x = np.arange(len(order))
ax.bar(x, mu, color=cols, width=0.72, edgecolor="white", linewidth=1)
ax.vlines(x, lo, hi, color=INK, lw=1.2)
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(x, order, fontsize=10)
ax.tick_params(axis="x", length=0)
ax.set_xlabel("DanceTrack val sequence")
ax.set_ylabel("Δ HOTA vs OC-SORT (points)")
from matplotlib.patches import Patch
ax.legend([Patch(color=GOOD), Patch(color=BAD), Patch(color="#C9CFD8")],
          ["better in every seed", "worse in every seed", "depends on the seed"], loc="upper left", fontsize=12)
save(fig, "4_per_sequence_hota.png")

# ---------------------------------------------------------------- 5. why prediction gains barely move HOTA
# error episodes of OC-SORT's first-round association (association_headroom, recoverability, all scopes)
rec = next(r for r in csv.DictReader(open(EV / "association_headroom/recoverability.csv"))
           if r["drive"] == "ocsort" and r["scope"] == "all")
ep = {k: int(rec["onset_" + k]) for k in ("A0", "A1", "A2", "B", "C", "D", "E")}
total = int(rec["onsets"])
cats = [("Fixable by a better box", ep["B"] + ep["C"], GOOD),
        ("Correct detection missing", ep["A0"] + ep["A1"] + ep["A2"], BASE),
        ("Ground-truth identity ambiguous", ep["E"], BASE),
        ("Identity already lost earlier", ep["D"], BASE)]
assert sum(c[1] for c in cats) == total, (sum(c[1] for c in cats), total)
fig = plt.figure(figsize=(13.33, 6.0))
title(fig, "Why better prediction barely changes HOTA",
      "First-round association on DanceTrack val, OC-SORT tracker state")
# left: stat tiles
fig.text(0.05, 0.70, "0.3%", fontsize=54, fontweight="bold", color=STD, va="top")
fig.text(0.05, 0.52, "of association decisions change\nwhen the GRU replaces the Kalman box", fontsize=14,
         va="top")
fig.text(0.05, 0.36, "1.7×", fontsize=54, fontweight="bold", color=STD, va="top")
fig.text(0.05, 0.18, "when they differ, the GRU is right\n1.7× as often (291 vs 171 decisions)", fontsize=14,
         va="top")
ax = fig.add_axes([0.53, 0.14, 0.43, 0.58])
y = np.arange(len(cats))
vals = [c[1] / total * 100 for c in cats]
ax.barh(y, vals, color=[c[2] for c in cats], height=0.62, edgecolor="white")
ax.set_yticks(y, [c[0] for c in cats], fontsize=12.5)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 50)
ax.set_xlabel("Share of association-error episodes (%)")
for yi, v in zip(y, vals):
    ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=12.5)
ax.set_title(f"What causes OC-SORT's {total:,} association-error episodes", fontsize=14, loc="left",
             fontweight="bold", color=INK)
save(fig, "5_why_small_gain.png")

# ---------------------------------------------------------------- 6. speed
fig, ax = plt.subplots(figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.08, right=0.98, top=0.76, bottom=0.14)
title(fig, "The GRU adds 0.33 ms per frame, negligible next to the detector",
      "Tracker time per frame on an Apple M2 Pro (CPU), DanceTrack val, mean of 3 runs")
lab = ["OC-SORT", "+ GRU\n(before optimization)", "+ GRU\n(after optimization)"]
ms = [0.492, 1.401, 0.821]
bars = ax.bar(range(3), ms, color=[BASE, "#C9CFD8", NOISE], width=0.6, edgecolor="white")
label_bars(ax, bars, "{:.2f} ms", size=13)
ax.set_xticks(range(3), lab, fontsize=13)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Tracker time per frame (ms)")
ax.set_ylim(0, 1.7)
ax.text(0.98, 0.92, "YOLOX detector: about 220 ms per frame\nDetect + track: 4.45 vs 4.43 FPS",
        transform=ax.transAxes, ha="right", va="top", fontsize=13, color=MUTED)
save(fig, "6_speed.png")


def hota_row(p):
    lines = Path(p).read_text().splitlines()
    return dict(zip(lines[0].split(), map(float, lines[1].split())))


# ---------------------------------------------------------------- 7. learned vs hand-made motion models in tracking
CTRL = ROOT / "gru_runs/evaluations/tracking_standard_v1_val/diag_controls"
ctrl = {k: hota_row(CTRL / f"trackeval_diag_direct_{k}/pedestrian_summary.txt") for k in ("last_obs", "const_vel")}
base7 = hota_row(EV / "tracking_standard_v1_val/trackeval_eval_baseline_ocsort/pedestrian_summary.txt")
rows7 = [("Constant\nvelocity", ctrl["const_vel"]["HOTA"], 0, ctrl["const_vel"]["IDSW"], 0, "#C9CFD8"),
         ("Repeat\nlast box", ctrl["last_obs"]["HOTA"], 0, ctrl["last_obs"]["IDSW"], 0, "#C9CFD8"),
         ("Kalman filter\n(OC-SORT)", base7["HOTA"], 0, base7["IDSW"], 0, BASE)]
for v, n, col in VARS:
    s = SR["variants"][v]
    rows7.append((n.replace(" GRU", "\nGRU"), s["mean"]["HOTA"], s["std"]["HOTA"], s["mean"]["IDSW"],
                  s["std"]["IDSW"], col))
fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.06, right=0.98, top=0.74, bottom=0.2, wspace=0.22)
title(fig, "Hand-made motion models make tracking worse; the learned GRU makes it better",
      "Box predictor swapped into OC-SORT's first association step, everything else unchanged. GRUs: mean ± sd over 5 seeds")
for ax, (j, k, lab, fmt, lo, hi) in zip(axes, ((1, 2, "HOTA (higher is better)", "{:.2f}", 50.0, 52.8),
                                               (3, 4, "ID switches (lower is better)", "{:.0f}", 1800, 2160))):
    x = np.arange(len(rows7))
    vals = [r[j] for r in rows7]
    bars = ax.bar(x, vals, color=[r[5] for r in rows7], width=0.7, edgecolor="white", linewidth=1.5)
    for xi, r in zip(x, rows7):
        if r[k]:
            ax.errorbar(xi, r[j], yerr=r[k], color=INK, lw=1.2, capsize=4)
    ax.axhline(base7["HOTA" if j == 1 else "IDSW"], color=INK, lw=1, ls="--")
    for xi, r in zip(x, rows7):
        ax.annotate(fmt.format(r[j]), (xi, r[j] + r[k]), xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=11.5)
    ax.set_ylim(lo, hi)
    ax.set_xticks(x, [r[0] for r in rows7], fontsize=10.5)
    ax.tick_params(axis="x", length=0)
    ax.set_title(lab, fontsize=14, fontweight="bold", loc="left", color=INK)
fig.text(0.04, 0.05, "Hand-made predictors and the standard/noise GRUs replace the Kalman box only for tracks with a full "
         "10-frame history (the partial-history GRU: 3+ frames). Axes zoomed in.", fontsize=10.5, color=MUTED)
save(fig, "7_motion_baselines.png")

# ---------------------------------------------------------------- 10. eligibility sweep (partial-trained GRU)
SW = _json.load(open(ROOT / "gru_runs/evaluations/eligibility_sweep/summary.json"))
ks = sorted(SW, key=int)
fig, axes = plt.subplots(1, 3, figsize=(13.33, 6.0))
fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.24, wspace=0.3)
title(fig, "Using the GRU on young tracks adds no HOTA but costs ID switches",
      "Partial-trained GRU (5 seeds), used only when at least K of the last 10 frames are observed. Mean ± sd over seeds")
for ax, (m, lab, fmt) in zip(axes, (("HOTA", "HOTA", "{:.2f}"), ("IDF1", "IDF1", "{:.2f}"),
                                   ("IDSW", "ID switches (lower is better)", "{:.0f}"))):
    mu = [np.mean(SW[k][m]) for k in ks]
    sd = [np.std(SW[k][m], ddof=1) for k in ks]
    ax.errorbar([int(k) for k in ks], mu, yerr=sd, color=GAP, lw=2.5, marker="o", ms=9, capsize=4,
                markeredgecolor="white", markeredgewidth=1.5)
    for k, v in zip(ks, mu):
        ax.annotate(fmt.format(v), (int(k), v), xytext=(10, 6), textcoords="offset points", fontsize=11)
    ax.axhline(SR["ocsort"][m], color=INK, lw=1.5, ls="--")
    ax.axhline(SR["variants"]["noise"]["mean"][m], color=NOISE, lw=1.5, ls=":")
    ax.set_xticks([int(k) for k in ks], [f"{k}\n({SW[k]['gru_frac'] * 100:.0f}%)" for k in ks])
    ax.set_xlabel("K, min. observed frames (GRU coverage)")
    ax.set_xlim(2, 11)
    ax.set_title(lab, fontsize=14, fontweight="bold", loc="left", color=INK)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=GAP, lw=2.5, marker="o"), Line2D([], [], color=NOISE, ls=":", lw=1.5),
            Line2D([], [], color=INK, ls="--", lw=1.5)],
           ["Partial-trained GRU at threshold K", "Noise-aug. GRU (standard training, K = 10)", "OC-SORT"],
           loc="lower center", ncol=3, fontsize=12.5, bbox_to_anchor=(0.5, 0.0))
save(fig, "10_eligibility_sweep.png")
