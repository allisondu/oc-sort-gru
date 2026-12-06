"""Tests for tools/sequence_conditions.py."""
import numpy as np
import pytest

from tools import sequence_conditions as sc


def _box(cx, cy, w=40.0, h=100.0):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def test_expand_seed_pattern():
    assert sc.expand("k10=sweep_partial_k10_s{0-2}") == ("k10", ["sweep_partial_k10_s0", "sweep_partial_k10_s1",
                                                                  "sweep_partial_k10_s2"])
    assert sc.expand("base=eval_baseline_ocsort") == ("base", ["eval_baseline_ocsort"])


def test_conditions_linear_motion_overlap_and_density():
    gt = {}
    for f in range(1, 21):
        a = _box(100 + 3 * f, 300)                       # linear: zero acceleration
        b = _box(100 + 3 * f + 5, 300) if f <= 10 else _box(600, 300)   # overlaps a for frames 1-10
        gt[f] = (np.array([1, 2]), np.array([a, b]))
    c = sc.sequence_conditions(gt)
    assert c["density"] == 2.0
    assert c["overlap"] == pytest.approx(20 / 40)        # both boxes overlap in 10 of 20 frames
    assert c["accel"] > 0                                # GT 2 jumps once at frame 11
    gt_lin = {f: (np.array([1]), np.array([_box(100 + 3 * f, 300)])) for f in range(1, 21)}
    assert sc.sequence_conditions(gt_lin)["accel"] == pytest.approx(0.0, abs=1e-12)


def test_spearman_and_permutation():
    x = np.arange(10.0)
    assert sc.spearman(x, x ** 3) == pytest.approx(1.0)
    r, p = sc.perm_p(x, -x, n=500)
    assert r == pytest.approx(-1.0) and p < 0.01
