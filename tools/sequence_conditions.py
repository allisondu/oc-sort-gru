"""
Per-sequence ΔHOTA against scene conditions measured from the ground truth (Person C).

    python tools/sequence_conditions.py --gt_root datasets/dancetrack/val \
        --trackeval_root gru_runs/evaluations/per_run_trackeval \
        --baseline eval_baseline_ocsort \
        --method "k10=sweep_partial_k10_s{0-4}" --method "noise=seed_noise_s{0-4}" \
        --out gru_runs/evaluations/sequence_conditions

For each method, the per-sequence HOTA is averaged over its seeds, then the
baseline's HOTA is subtracted. Each sequence's ground truth gives:

  accel      mean constant-velocity residual |c(t) - (2c(t-1) - c(t-2))| / h(t)
             over every GT box with two annotated predecessors (how non-linear
             the motion is; same measure as the gap sweep and ID-switch tool)
  overlap    fraction of GT boxes that overlap another GT box at IoU >= 0.3
             (people crossing / occluding one another)
  density    mean GT people per frame

Spearman rank correlation of ΔHOTA with each condition, with an exact-ish
permutation p-value (10,000 shuffles). With 25 sequences only a strong
relation is detectable; read the p-values that way.

Outputs: sequences.csv, summary.json, report.md, sequence_conditions.png.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.find_id_switches import iou_matrix, load_mot  # noqa: E402

CONDITIONS = (("accel", "Acceleration (mean CV residual / height)"),
              ("overlap", "Crowding (GT boxes overlapping another, IoU >= 0.3)"),
              ("density", "People per frame"))
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, REF_GREY = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


def expand(spec):
    """'k10=sweep_partial_k10_s{0-4}' -> ('k10', [sweep_partial_k10_s0, ..., _s4])."""
    name, pat = spec.split("=", 1)
    m = re.search(r"\{(\d+)-(\d+)\}", pat)
    runs = [pat] if not m else [pat[:m.start()] + str(i) + pat[m.end():] for i in range(int(m.group(1)), int(m.group(2)) + 1)]
    return name, runs


def read_hota(path):
    """Per-sequence HOTA in points (TrackEval writes fractions)."""
    with open(path) as f:
        return {r["seq"]: 100.0 * float(r["HOTA___AUC"]) for r in csv.DictReader(f) if r["seq"] != "COMBINED"}


def sequence_conditions(gt):
    """gt: load_mot output for one sequence -> {accel, overlap, density}."""
    tracks = {}
    n_boxes = n_overlap = 0
    for f, (ids, boxes) in gt.items():
        n_boxes += len(ids)
        if len(ids) > 1:
            iou = iou_matrix(boxes, boxes)
            np.fill_diagonal(iou, 0.0)
            n_overlap += int((iou.max(1) >= 0.3).sum())
        for i, b in zip(ids, boxes):
            tracks.setdefault(int(i), {})[f] = b
    acc = []
    for tr in tracks.values():
        for f in tr:
            if (f - 1) in tr and (f - 2) in tr:
                c = [((tr[k][0] + tr[k][2]) / 2, (tr[k][1] + tr[k][3]) / 2) for k in (f - 2, f - 1, f)]
                c = np.array(c)
                acc.append(np.linalg.norm(c[2] - (2 * c[1] - c[0])) / (tr[f][3] - tr[f][1]))
    return {"accel": float(np.mean(acc)) if acc else float("nan"),
            "overlap": n_overlap / max(n_boxes, 1),
            "density": n_boxes / max(len(gt), 1)}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x, y, n=10000, seed=0):
    r = spearman(x, y)
    rng = np.random.default_rng(seed)
    null = np.array([spearman(x, rng.permutation(y)) for _ in range(n)])
    return r, float((np.sum(np.abs(null) >= abs(r)) + 1) / (n + 1))


def plot(out, seqs, cond, delta, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(delta)
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(4.6 * len(CONDITIONS), 4.2), sharey=True)
    for ax, (key, label) in zip(axes, CONDITIONS):
        x = np.array([cond[s][key] for s in seqs])
        for i, n in enumerate(names):
            y = np.array([delta[n][s] for s in seqs])
            r, p = stats[n][key]
            ax.scatter(x, y, s=60, color=SERIES[i], edgecolor="white", linewidth=1.5, zorder=3,
                       label="{} (Spearman {:+.2f}, p = {:.2f})".format(n, r, p))
        ax.axhline(0, color=REF_GREY, lw=1, ls="--", zorder=1)
        ax.set_xlabel(label, fontsize=9, color=TEXT2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8.5)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=TEXT)
    axes[0].set_ylabel("ΔHOTA vs OC-SORT (seed mean)", fontsize=9.5, color=TEXT2)
    fig.suptitle("Per-sequence ΔHOTA vs scene conditions (DanceTrack val, {} sequences)".format(len(seqs)),
                 fontsize=11.5, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(out, "sequence_conditions.png"), dpi=150, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--gt_root", required=True)
    ap.add_argument("--trackeval_root", required=True, help="folder of <run>/pedestrian_detailed.csv")
    ap.add_argument("--baseline", default="eval_baseline_ocsort")
    ap.add_argument("--method", action="append", required=True, metavar="NAME=RUN{a-b}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--permutations", type=int, default=10000)
    args = ap.parse_args(argv)

    base = read_hota(os.path.join(args.trackeval_root, args.baseline, "pedestrian_detailed.csv"))
    seqs = sorted(base)
    cond = {s: sequence_conditions(load_mot(os.path.join(args.gt_root, s, "gt", "gt.txt"), is_gt=True)) for s in seqs}
    delta, runs_used = {}, {}
    for spec in args.method:
        name, runs = expand(spec)
        H = [read_hota(os.path.join(args.trackeval_root, r, "pedestrian_detailed.csv")) for r in runs]
        delta[name] = {s: float(np.mean([h[s] for h in H]) - base[s]) for s in seqs}
        runs_used[name] = runs
    stats = {n: {k: perm_p(np.array([cond[s][k] for s in seqs]), np.array([delta[n][s] for s in seqs]),
                           args.permutations) for k, _ in CONDITIONS} for n in delta}

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sequences.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq", "baseline_hota"] + [k for k, _ in CONDITIONS] + ["dHOTA_" + n for n in delta])
        for s in seqs:
            w.writerow([s, round(base[s], 4)] + [round(cond[s][k], 5) for k, _ in CONDITIONS]
                       + [round(delta[n][s], 4) for n in delta])
    summary = {"baseline": args.baseline, "runs": runs_used, "sequences": len(seqs),
               "spearman": {n: {k: {"rho": r, "p_perm": p} for k, (r, p) in v.items()} for n, v in stats.items()},
               "mean_dHOTA": {n: float(np.mean(list(d.values()))) for n, d in delta.items()},
               "sequences_better": {n: int(sum(v > 0 for v in d.values())) for n, d in delta.items()}}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    L = ["# Per-sequence ΔHOTA vs scene conditions", "",
         "Baseline `{}`; ΔHOTA = seed-mean HOTA minus baseline, per sequence. Conditions from the GT "
         "(see `tools/sequence_conditions.py`).".format(args.baseline), "",
         "| method | seeds | mean ΔHOTA | better / worse | " + " | ".join("ρ {}".format(k) for k, _ in CONDITIONS) + " |",
         "|---|---|---|---|" + "---|" * len(CONDITIONS)]
    for n in delta:
        b = summary["sequences_better"][n]
        L.append("| {} | {} | {:+.2f} | {} / {} | ".format(n, len(runs_used[n]), summary["mean_dHOTA"][n], b, len(seqs) - b)
                 + " | ".join("{:+.2f} (p {:.2f})".format(*stats[n][k]) for k, _ in CONDITIONS) + " |")
    L += ["", "| sequence | baseline HOTA | " + " | ".join(k for k, _ in CONDITIONS) + " | "
          + " | ".join("Δ " + n for n in delta) + " |", "|---|---|" + "---|" * (len(CONDITIONS) + len(delta))]
    for s in sorted(seqs, key=lambda s: -delta[list(delta)[0]][s]):
        L.append("| {} | {:.2f} | ".format(s, base[s]) + " | ".join("{:.4f}".format(cond[s][k]) for k, _ in CONDITIONS)
                 + " | " + " | ".join("{:+.2f}".format(delta[n][s]) for n in delta) + " |")
    L += ["", "![](sequence_conditions.png)", ""]
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(L))
    plot(args.out, seqs, cond, delta, stats)
    print(json.dumps(summary["spearman"], indent=1))
    return summary


if __name__ == "__main__":
    main()
