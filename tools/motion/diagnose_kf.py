"""Why does OC-SORT's Kalman filter score below constant velocity on clean GT boxes?

Tests three explanations on the one-step val setup:
  1. Center vs size: swap the KF's center and size with constant velocity's.
     If 'KF center + CV size' recovers most of the gap, the size/aspect model is the problem;
     if 'CV center + KF size' does, it's the position/velocity lag.
  2. Smoothing: the tracker's velocity process noise (Q_vel = 0.01) is tiny compared to
     position (Q = 1), so velocity is averaged over many frames and lags real changes.
     Sweep q_vel; IoU should rise toward CV as q_vel grows.
  3. Warm-up: K=10 gives the filter only 9 updates. Longer histories show whether the
     result depends on the filter not having converged.

  python tools/motion/diagnose_kf.py --gt-root dancetrack_gt --out results/kf_diag.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from motion_models import data  # noqa: E402
from motion_models.baselines import ConstantVelocity, OCSortKF  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt-root", default="dancetrack_gt")
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--out", default="results/kf_diag.csv")
    a = p.parse_args()

    bank = data.TrackBank(data.load_tracks(Path(a.gt_root) / "val"))
    Kmax = max(a.K, 30)
    tg = bank.targets_with_history(Kmax, stride=a.stride)     # same targets for every row
    acc = bank.accel(tg); q50, q90 = np.quantile(acc, [0.5, 0.9])
    lin, hi = acc <= q50, acc > q90

    def hist(K):
        return data.sample_histories(bank, tg, 1, K)

    h, d, v, t, _ = hist(a.K)
    cv, kf = ConstantVelocity().predict(h, d, v), OCSortKF().predict(h, d, v)
    rows = []

    def add(group, name, pr):
        i = data.iou_cxcywh(pr, t)
        ce = np.linalg.norm(pr[:, :2] - t[:, :2], axis=1)
        rows.append({"test": group, "variant": name, "Mean IoU": i.mean(),
                     "IoU near-linear": i[lin].mean(), "IoU high accel": i[hi].mean(),
                     "Center err px": ce.mean(),
                     "w err %": 100 * np.abs(pr[:, 2] / t[:, 2] - 1).mean(),
                     "h err %": 100 * np.abs(pr[:, 3] / t[:, 3] - 1).mean()})

    add("baseline", "Const. velocity", cv)
    add("baseline", "KF (OC-SORT)", kf)
    add("1 swap", "KF center + CV size", np.concatenate([kf[:, :2], cv[:, 2:]], 1))
    add("1 swap", "CV center + KF size", np.concatenate([cv[:, :2], kf[:, 2:]], 1))
    add("1 swap", "KF center + last size", np.concatenate([kf[:, :2], h[:, -1, 2:]], 1))
    for q in [0.01, 0.1, 1.0, 10.0, 100.0]:
        add("2 q_vel", f"KF q_vel={q}", OCSortKF(q_vel=q).predict(h, d, v))
    for r in [0.1, 1.0]:
        add("2 r_scale", f"KF r_scale={r}", OCSortKF(r_scale=r).predict(h, d, v))
    for K in sorted({a.K, 20, 30}):
        hh, dd, vv, _, _ = hist(K)
        add("3 warm-up", f"KF K={K}", OCSortKF().predict(hh, dd, vv))

    df = pd.DataFrame(rows)
    pd.set_option("display.float_format", "{:.4f}".format); pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    print(f"n = {len(tg):,} targets (all with >= {Kmax} prior frames)\n")
    print(df.to_string(index=False))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
