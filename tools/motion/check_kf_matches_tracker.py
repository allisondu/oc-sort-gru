"""Check that motion_models.OCSortKF and history_from_ocsort match the repo tracker exactly.
   python tools/motion/check_kf_matches_tracker.py --gt-root dancetrack_gt  (needs filterpy)"""
import argparse, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser(); ap.add_argument("--gt-root", default="dancetrack_gt"); A = ap.parse_args()
from motion_models import data
from motion_models.baselines import OCSortKF
from motion_models.predictor import history_from_ocsort
from trackers.ocsort_tracker.ocsort import KalmanBoxTracker
bank = data.TrackBank(data.load_tracks(A.gt_root + "/val"))
rng = np.random.default_rng(0)
for gap, drop in [(1, 0.0), (7, 0.0)]:
    tg = rng.choice(bank.targets_with_history(10 + gap), 300, replace=False)
    h, d, v, t, g = data.sample_histories(bank, tg, gap, 10, rng, drop_p=drop)
    ours = OCSortKF().predict(h, d, v)
    ref = []; hist_ok = True
    for i in range(len(h)):
        times = d[i][v[i]].astype(int); boxes = data.cxcywh_to_xyxy(h[i][v[i]])
        trk = KalmanBoxTracker(np.r_[boxes[0], 1.0], delta_t=3)
        trk.observations[0] = np.r_[boxes[0], 1.0]  # tracker doesn't store its creation box; add it so histories line up
        obs = dict(zip(times, boxes))
        for tau in range(times[0] + 1, 1):
            p = trk.predict()
            if tau == 0: ref.append(data.xyxy_to_cxcywh(p[0])); break
            trk.update(np.r_[obs[tau], 1.0] if tau in obs else None)
        hh, dd, vv = history_from_ocsort(trk, 10)
        hist_ok &= np.allclose(dd[vv], d[i][v[i]]) and np.allclose(hh[vv], h[i][v[i]])
    ref = np.array(ref)
    print(f"gap={gap}: max |ours - repo tracker| = {np.abs(ours - ref).max():.2e} px ; history_from_ocsort matches: {hist_ok}")
