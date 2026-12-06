"""
Plot a gap sweep (gru_motion.eval_gap_sweep output dir).

    python tools/plot_gap_sweep.py gru_runs/evaluations/gap_sweep_clean [--methods ...]

Writes into the sweep dir:
  gap_sweep_motion_hist.png  mean IoU and fraction IoU < 0.3 vs gap; all anchors /
                             near-linear / high-acceleration history (tertiles)
  gap_sweep_motion_gap.png   same, split by how non-linear the motion was DURING the
                             gap (diagnostic: uses the hidden ground truth)
  gap_sweep_short.png        gaps 0-5 only, all anchors, linear axis (the range where
                             the tracker actually queries the GRU)

Colour = model (fixed categorical order, learned models first); line style =
variant: solid = autoregressive rollout, gap-conditioned model or baseline,
markers only = direct query (defined only on the checkpoint's supported gaps).
last_obs is a grey dashed
reference. x = gap on a log scale of the horizon (gap + 1).
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference categorical palette (light mode), fixed order, never cycled
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REF_GREY = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DEFAULT_BASELINES = ["kalman_win", "kalman_track", "const_vel"]
TICK_GAPS = [0, 1, 2, 3, 5, 10, 20, 30]


def load(sweep_dir):
    with open(os.path.join(sweep_dir, "summary.json")) as f:
        summary = json.load(f)
    curves = defaultdict(dict)                    # (grouping, category, method) -> {gap: row}
    with open(os.path.join(sweep_dir, "curves.csv")) as f:
        for r in csv.DictReader(f):
            curves[(r["grouping"], r["category"], r["method"])][int(r["gap"])] = r
    return summary, curves


def style_map(summary, methods):
    """Colour per entity (model name or baseline), learned models first, in fixed order."""
    models = [n for n in summary["models"] if any(m in (n + "_direct", n + "_ar", n + "_gc") for m in methods)]
    entities = models + [m for m in methods if m in DEFAULT_BASELINES or (
        m not in summary["learned_methods"] and m != "last_obs")]
    entities = list(dict.fromkeys(entities))
    if len(entities) > len(SERIES):
        raise SystemExit("too many series ({}) for the palette; pass fewer --methods".format(len(entities)))
    colour = {e: SERIES[i] for i, e in enumerate(entities)}
    styles = {}
    for m in methods:
        if m == "last_obs":
            styles[m] = dict(color=REF_GREY, ls="--", lw=1.5, marker=None, label="last observation")
            continue
        base = next((n for n in models if m in (n + "_direct", n + "_ar", n + "_gc")), m)
        if m.endswith("_gc") and base in models:
            styles[m] = dict(color=colour[base], ls="-", lw=2, marker=None, label=base + " (gap-conditioned)")
        elif m.endswith("_direct") and base in models:
            styles[m] = dict(color=colour[base], ls="none", lw=0, marker="o", ms=8, mec="white", mew=1.5,
                             zorder=5, label=m + " (direct)")
        elif m.endswith("_ar") and base in models:
            styles[m] = dict(color=colour[base], ls="-", lw=2, marker=None, label=m + " (rollout)")
        else:
            styles[m] = dict(color=colour[m], ls="-", lw=2, marker=None, label=m)
    return styles


def setup_axis(ax, log_x, max_gap):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if log_x:
        ax.set_xscale("log")
        ticks = [g for g in TICK_GAPS if g <= max_gap]
        ax.set_xticks([g + 1 for g in ticks])
        ax.set_xticklabels([str(g) for g in ticks])
        ax.minorticks_off()
        ax.set_xlim(0.9, max_gap + 1.1)


def plot_grid(summary, curves, methods, styles, panels, path, title, max_gap, log_x=True):
    metrics = [("iou_mean", "Mean IoU with target  (higher is better)"),
               ("iou_lt_0.3", "Fraction with IoU < 0.3  (lower is better)")]
    fig, axes = plt.subplots(len(metrics), len(panels), figsize=(4.6 * len(panels), 7.4), sharey="row",
                             squeeze=False)
    for i, (key, ylabel) in enumerate(metrics):
        for j, (grouping, cat, ptitle) in enumerate(panels):
            ax = axes[i][j]
            setup_axis(ax, log_x, max_gap)
            n = None
            for m in methods:
                c = curves.get((grouping, cat, m))
                if not c:
                    continue
                gaps = [g for g in sorted(c) if g <= max_gap]
                x = [g + 1 if log_x else g for g in gaps]
                ax.plot(x, [float(c[g][key]) for g in gaps], **styles[m])
                n = n or c[gaps[0]]["n"]
            if i == 0:
                ax.set_title("{}\n(n = {} anchors)".format(ptitle, n), color=TEXT, fontsize=10.5, loc="left")
            if i == len(metrics) - 1:
                ax.set_xlabel("missed frames (gap)", color=TEXT2, fontsize=9.5)
            if j == 0:
                ax.set_ylabel(ylabel, color=TEXT2, fontsize=9.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False, fontsize=9.5,
               labelcolor=TEXT, bbox_to_anchor=(0.5, -0.005))
    noise = (summary.get("history_noise") or {}).get("preset", "none")
    fig.suptitle("{}  -  history noise: {}".format(title, noise), color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_dir")
    ap.add_argument("--methods", nargs="*", default=None,
                    help="methods to plot (default: last_obs, Kalman x2, const_vel and every learned method)")
    args = ap.parse_args(argv)
    summary, curves = load(args.sweep_dir)
    methods = args.methods or (["last_obs"] + [m for m in DEFAULT_BASELINES if m in summary["methods"]]
                               + summary["learned_methods"])
    unknown = [m for m in methods if m not in summary["methods"]]
    if unknown:
        raise SystemExit("not in this sweep: {}".format(unknown))
    styles = style_map(summary, methods)
    G = summary["samples"]["max_gap"]
    out = []
    out.append(plot_grid(summary, curves, methods, styles,
                         [("all", "all", "All anchors"),
                          ("motion_hist", "near_linear", "Near-linear history"),
                          ("motion_hist", "high_accel", "High-acceleration history")],
                         os.path.join(args.sweep_dir, "gap_sweep_motion_hist.png"),
                         "Prediction across occlusion gaps, by motion before the gap", G))
    out.append(plot_grid(summary, curves, methods, styles,
                         [("all", "all", "All anchors"),
                          ("motion_gap", "near_linear", "Near-linear during gap"),
                          ("motion_gap", "high_accel", "High-acceleration during gap")],
                         os.path.join(args.sweep_dir, "gap_sweep_motion_gap.png"),
                         "DIAGNOSTIC: by motion during the (hidden) gap", G))
    out.append(plot_grid(summary, curves, methods, styles,
                         [("all", "all", "All anchors, gaps 0-5"),
                          ("motion_hist", "high_accel", "High-acceleration history, gaps 0-5")],
                         os.path.join(args.sweep_dir, "gap_sweep_short.png"),
                         "Short gaps (where OC-SORT+GRU queries the GRU)", min(G, 5), log_x=False))
    for p in out:
        print(p)


if __name__ == "__main__":
    main()
