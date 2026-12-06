"""Evaluate baselines and trained checkpoints on DanceTrack val GT.

Produces
  one_step.csv   next-box prediction from K clean boxes (same setup as the first slide),
                 with accel bins, tail failure rate, size-normalized center error, timing
  gap_sweep.csv  prediction g frames after the last observation (occlusion), g in --gaps
  gap_sweep.png  IoU and IoU<0.3 rate vs gap
Checkpoints named like  <name>_s<seed>.pt  are grouped and reported as mean ± std.

  python tools/motion/eval_motion.py --ckpts "ckpts/*.pt" --out results/motion
"""
import argparse
import glob
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from motion_models import data  # noqa: E402
from motion_models.baselines import ConstantPosition, ConstantVelocity, OCSortKF  # noqa: E402
from motion_models.predictor import MotionPredictor  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--gt-root", default="dancetrack_gt")
    p.add_argument("--ckpts", nargs="*", default=[], help="checkpoint paths or globs")
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 3, 5, 10, 15, 20, 30])
    p.add_argument("--gap-stride", type=int, default=3, help="subsample targets for the gap sweep")
    p.add_argument("--out", default="results/motion")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def group_name(path):
    return re.sub(r"_s\d+$", "", Path(path).stem)


def metrics(pred, tgt, masks):
    i = data.iou_cxcywh(pred, tgt)
    ce = np.linalg.norm(pred[:, :2] - tgt[:, :2], axis=1)
    diag = np.hypot(tgt[:, 2], tgt[:, 3])
    row = {"Mean IoU": i.mean(), "IoU<0.3 %": 100 * (i < 0.3).mean(),
           "IoU<0.5 %": 100 * (i < 0.5).mean(), "IoU p5": np.percentile(i, 5),
           "Center err px": ce.mean(), "Center err / diag %": 100 * (ce / diag).mean()}
    for name, m in masks.items():
        row[f"IoU {name}"] = i[m].mean()
    return row


def aggregate(rows):
    """rows: list of (group, dict). Returns DataFrame with mean and '±std' columns."""
    by = defaultdict(list)
    for gname, r in rows:
        by[gname].append(r)
    out = {}
    for gname, rs in by.items():
        df = pd.DataFrame(rs)
        mean = df.mean(numeric_only=True)
        if len(rs) > 1:
            std = df.std(numeric_only=True)
            mean = pd.concat([mean, std.add_suffix(" ±")])
        mean["n_seeds"] = len(rs)
        out[gname] = mean
    return pd.DataFrame(out).T


def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bank = data.TrackBank(data.load_tracks(Path(a.gt_root) / "val"))
    paths = sorted({p for g in a.ckpts for p in glob.glob(g)})
    nets = [(group_name(p), MotionPredictor.load(p, a.device)) for p in paths]
    base = [("Const. position", ConstantPosition()), ("Const. velocity", ConstantVelocity()),
            ("KF (OC-SORT)", OCSortKF())]
    predictors = base + nets
    print(f"val frames {len(bank):,}; {len(nets)} checkpoints in "
          f"{len({g for g, _ in nets})} groups")

    # ---------------- one-step, clean, full K history --------------------- #
    tg = bank.targets_with_history(a.K)
    h, d, v, t, _ = data.sample_histories(bank, tg, 1, a.K)
    acc = bank.accel(tg)
    q50, q90 = np.quantile(acc, [0.5, 0.9])
    masks = {"near-linear (bottom 50%)": acc <= q50, "mid (50-90%)": (acc > q50) & (acc <= q90),
             "high accel (top 10%)": acc > q90}
    rows = []
    for gname, p in predictors:
        t0 = time.perf_counter(); pr = p.predict(h, d, v); dtime = time.perf_counter() - t0
        r = metrics(pr, t, masks); r["µs/pred (batched)"] = dtime / len(h) * 1e6
        rows.append((gname, r))
    one = aggregate(rows)
    one.to_csv(out / "one_step.csv")
    pd.set_option("display.float_format", "{:.4f}".format); pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    print(f"\nOne-step, K={a.K}, n={len(h):,} (accel bins: q50={q50:.4f}, q90={q90:.4f})")
    print(one[[c for c in one.columns if not c.endswith(" ±")]].T)

    # ---------------- gap sweep (trailing occlusion) ----------------------- #
    gmax = max(a.gaps)
    tg = bank.targets_with_history(a.K + gmax - 1, stride=a.gap_stride)   # same targets for every gap
    rows = []
    for g in a.gaps:
        h, d, v, t, _ = data.sample_histories(bank, tg, g, a.K)
        for gname, p in predictors:
            i = data.iou_cxcywh(p.predict(h, d, v), t)
            rows.append({"gap": g, "predictor": gname, "IoU": i.mean(),
                         "IoU<0.3 %": 100 * (i < 0.3).mean()})
    gs = pd.DataFrame(rows).groupby(["predictor", "gap"]).agg(["mean", "std"]).reset_index()
    gs.columns = [" ".join(c).strip() for c in gs.columns]
    gs.to_csv(out / "gap_sweep.csv", index=False)
    print(f"\nGap sweep, n={len(tg):,} targets per gap")
    print(gs.pivot(index="gap", columns="predictor", values="IoU mean"))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for name, df in gs.groupby("predictor"):
            for k, col in enumerate(["IoU", "IoU<0.3 %"]):
                ax[k].errorbar(df["gap"], df[f"{col} mean"], yerr=df[f"{col} std"].fillna(0),
                               marker="o", ms=3, capsize=2, label=name)
        ax[0].set_ylabel("Mean IoU with true box"); ax[1].set_ylabel("% predictions with IoU < 0.3")
        for x in ax:
            x.set_xlabel("frames since last observation"); x.grid(alpha=.3)
        ax[0].legend(fontsize=8)
        fig.suptitle(f"DanceTrack val: prediction across occlusion gaps (K={a.K})")
        fig.tight_layout(); fig.savefig(out / "gap_sweep.png", dpi=150)
    except ImportError:
        pass
    print("\nwrote", out)


if __name__ == "__main__":
    main()
