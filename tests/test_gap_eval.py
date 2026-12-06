"""Tests for tools/eval_gap_offline.py (evaluation code only).   python tests/test_gap_eval.py"""
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tools"))
from eval_gap_offline import const_vel, kalman_gap_predict          # noqa: E402
from gru_motion.augment import apply_trailing_gaps                  # noqa: E402
from gru_motion.features import xyxy_to_cxcywh                      # noqa: E402
from trackers.ocsort_tracker.ocsort import OCSort                   # noqa: E402


def _box(f):
    return np.array([100. + 5 * f + 0.3 * f * f, 50. + 2 * f, 160. + 5 * f + 0.3 * f * f, 250. + 2 * f])


def test_kalman_gap_matches_ocsort_tracker():
    for g in range(4):
        trk = OCSort(det_thresh=0.6)
        miss = set(range(11 - g, 11))                       # frames 1..10 = window, target 11
        for f in range(1, 11):
            trk.update(np.empty((0, 5)) if f in miss else np.r_[_box(f), .95][None], (1000, 1000), (1000, 1000))
        t = trk.trackers[0]
        t.predict()
        expected = t.history[-1][0][:4]
        hist = np.stack([_box(f) for f in range(1, 11)])
        mask = np.array([0.0 if f in miss else 1.0 for f in range(1, 11)])
        assert np.allclose(kalman_gap_predict(hist, mask), expected), g


def test_const_vel_horizon():
    hist = np.stack([xyxy_to_cxcywh(np.array([10. * f, 0, 10. * f + 50, 100])) for f in range(10)])[None]
    for g in range(4):
        b, m = apply_trailing_gaps(hist, np.ones((1, 10)), np.array([g]))
        p = const_vel(b, g)
        assert np.isclose(p[0, 0], xyxy_to_cxcywh(np.array([100., 0, 150, 100]))[0])   # frame 10 = target


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
