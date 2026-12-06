"""
Targeted tests for the noise-augmented comparison tools (evaluation code only).

    python tests/test_noise_eval.py
"""
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tools"))

from gru_motion.augment import BoxNoiseConfig                      # noqa: E402
from compare_noise_tracking import paired, pair_stats              # noqa: E402
from eval_noise_offline_compare import per_frame_noisy_data        # noqa: E402

CFG = BoxNoiseConfig(0.025, 0.025, 0.025, 0.025, 1.0, 3.0)


def _data():
    return {"s": {1: {f: np.array([100. + f, 50., 160. + f, 250.]) for f in range(1, 30)},
                  2: {f: np.array([400., 80. + f, 470., 300. + f]) for f in range(5, 25)}}}


def test_per_frame_noise_deterministic_and_non_mutating():
    d = _data()
    ref = {i: {f: b.copy() for f, b in fr.items()} for i, fr in d["s"].items()}
    a, b = per_frame_noisy_data(d, CFG, 542), per_frame_noisy_data(d, CFG, 542)
    c = per_frame_noisy_data(d, CFG, 7)
    for i in ref:
        assert set(a["s"][i]) == set(ref[i])                                   # same frames, same ids
        for f in ref[i]:
            assert np.array_equal(d["s"][i][f], ref[i][f])                    # input untouched
            assert np.array_equal(a["s"][i][f], b["s"][i][f])                  # deterministic
            assert not np.allclose(a["s"][i][f], ref[i][f])                    # perturbed
            w, h = a["s"][i][f][2] - a["s"][i][f][0], a["s"][i][f][3] - a["s"][i][f][1]
            assert w > 0 and h > 0
    assert not np.allclose(a["s"][1][3], c["s"][1][3])                        # seed matters
    z = per_frame_noisy_data(d, BoxNoiseConfig(), 542)                        # zero noise = identity
    assert all(np.allclose(z["s"][i][f], ref[i][f]) for i in ref for f in ref[i])


def test_pair_stats_counts():
    # 6 rows; decisions (-1 = unmatched); outcomes: 0 correct, 1 wrong_det, 2 missed, 3 unmatched_ok
    R = {"dec_a": np.array([0, 1, -1, 2, 3, 4.]), "dec_b": np.array([0, 2, 5, -1, 3, 9.]),
         "out_a": np.array([0, 0, 2, 1, 0, 0.]), "out_b": np.array([0, 1, 0, 2, 0, 1.]),
         "track_gt": np.array([1, 2, 3, 4, 5, -1.]), "eligible": np.array([1, 1, 0, 1, 1, 1.])}
    s = pair_stats(R, "a", "b")
    assert s["disagreements"] == 4 and s["on_eligible_rows"] == 3 and s["on_kalman_rows_knock_on"] == 1
    assert s["different_detection"] == 2 and s["a_matched_b_unmatched"] == 1 and s["b_matched_a_unmatched"] == 1
    assert s["a_correct_b_not"] == 1 and s["b_correct_a_not"] == 1 and s["neither_correct"] == 1
    assert s["track_gt_unknown"] == 1 and s["net_a_minus_b"] == 0


def test_paired_statistics():
    rng = np.random.default_rng(0)
    r = paired([1.0] * 10, rng)
    assert r["improved"] == 10 and r["sign_flip_p"] < 0.01 and r["macro_mean"] == 1.0
    r = paired([1, -1] * 5, rng)
    assert r["improved"] == 5 and r["worse"] == 5 and r["sign_flip_p"] > 0.9
    r = paired([-2, -2, 1], rng, lower_better=True)
    assert r["improved"] == 2 and r["worse"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
