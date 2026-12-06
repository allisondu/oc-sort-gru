"""Tests for gru_motion.eval_gap_sweep (Person C occlusion sweep)."""
import json
import os

import numpy as np
import pytest

from gru_motion import eval_gap_sweep as gs
from gru_motion.features import cxcywh_to_xyxy, xyxy_to_cxcywh
from trackers.ocsort_tracker.ocsort import KalmanBoxTracker


def _track(n, start=1, v=(3.0, -1.0), acc=(0.0, 0.0), size=(40.0, 100.0), wobble=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n):
        cx = 300 + v[0] * k + 0.5 * acc[0] * k * k + wobble * np.sin(0.7 * k)
        cy = 400 + v[1] * k + 0.5 * acc[1] * k * k + wobble * np.cos(0.5 * k)
        w, h = size[0] + rng.normal(0, 0.01), size[1]
        out[start + k] = cxcywh_to_xyxy(np.array([cx, cy, w, h]))
    return out


# ----------------------------------------------------------------------------- anchors

def test_anchors_require_full_contiguous_window():
    fr = _track(60)
    del fr[30]                                           # annotation hole splits the track into 1..29, 31..60
    data = {"s": {7: fr}}
    G = 5
    anchors = gs.enumerate_anchors(data, G)
    for _, _, a in anchors:
        assert all((a - 9 + k) in fr for k in range(10 + G + 1))
    got = sorted(a for _, _, a in anchors)
    want = list(range(10, 29 - G - 1 + 1)) + list(range(31 + 9, 60 - G - 1 + 1))
    assert got == want


def test_anchor_stride():
    data = {"s": {1: _track(100)}}
    a1 = [a for *_, a in gs.enumerate_anchors(data, 3, 1)]
    a5 = [a for *_, a in gs.enumerate_anchors(data, 3, 5)]
    assert a5 == [a for a in a1 if a % 5 == 0]


# ----------------------------------------------------------------------------- Kalman equivalence

@pytest.mark.parametrize("acc", [(0.0, 0.0), (0.4, -0.3)])
def test_kf_extrapolation_matches_real_tracker(acc):
    fr = _track(40, acc=acc, wobble=2.0)
    hist = np.array([fr[1 + k] for k in range(10)])
    steps = 30
    # reference: the real OC-SORT object, predict() + update(None) each missed frame
    trk = KalmanBoxTracker(np.r_[hist[0], 1.0], delta_t=3)
    for b in hist[1:]:
        trk.predict()
        trk.update(np.r_[b, 1.0])
    ref = []
    for _ in range(steps):
        ref.append(trk.predict()[0])
        trk.update(None)
    X = gs.kf_state_window(hist)[None]
    got = gs.kf_extrapolate(X, steps)[0]
    np.testing.assert_allclose(got, np.array(ref), rtol=1e-10, atol=1e-8)


def test_kf_scale_guard_matches_real_tracker():
    # shrinking box: the scale velocity would drive the area negative; OC-SORT zeroes it
    fr = {1 + k: cxcywh_to_xyxy(np.array([300.0, 300.0, 60 - 5 * k, 150 - 12 * k])) for k in range(10)}
    hist = np.array([fr[1 + k] for k in range(10)])
    trk = KalmanBoxTracker(np.r_[hist[0], 1.0], delta_t=3)
    for b in hist[1:]:
        trk.predict()
        trk.update(np.r_[b, 1.0])
    ref = []
    for _ in range(30):
        ref.append(trk.predict()[0])
        trk.update(None)
    got = gs.kf_extrapolate(gs.kf_state_window(hist)[None], 30)[0]
    np.testing.assert_allclose(got, np.array(ref), rtol=1e-10, atol=1e-8)


def test_kf_track_state_equals_window_state_for_fresh_track():
    fr = _track(30, wobble=1.0)
    st = gs.kf_states_track(fr, [10])
    hist = np.array([fr[1 + k] for k in range(10)])
    np.testing.assert_allclose(st[10], gs.kf_state_window(hist), rtol=1e-12)


# ----------------------------------------------------------------------------- simple baselines

def test_const_vel_exact_on_linear_motion():
    fr = _track(50, v=(4.0, 2.0))
    a, G = 10, 20
    full = xyxy_to_cxcywh(np.array([fr[a - 9 + k] for k in range(10 + G + 1)]))
    p, clipped = gs.extrapolate_const_vel(full[None, :10], np.arange(1, G + 2), 1)
    np.testing.assert_allclose(p[0, :, :2], full[10:, :2], atol=1e-9)
    assert not clipped.any()


def test_gap_windows_layout():
    hist = np.arange(10 * 4, dtype=float).reshape(1, 10, 4) + 1
    for g in range(4):
        b, m = gs.gap_windows(hist, g)
        assert m[0].tolist() == [1.0] * (10 - g) + [0.0] * g
        np.testing.assert_array_equal(b[0, :10 - g], hist[0, g:])
        assert np.all(b[0, 10 - g:] == 0)


def test_gap_windows_match_tracker_window_builder():
    from gru_motion.features import build_window
    fr = _track(40, wobble=2.0)
    a = 20
    hist = xyxy_to_cxcywh(np.array([fr[a - 9 + k] for k in range(10)]))[None]
    for g in range(6):
        seen = {f: b for f, b in fr.items() if f <= a}           # frames a+1..a+g missed, target a+g+1
        bw, mw = build_window(seen, a + g + 1, 10)
        b, m = gs.gap_windows(hist, g)
        np.testing.assert_array_equal(m[0], mw)
        np.testing.assert_allclose(b[0], bw, atol=1e-9)


def test_supported_direct_gaps():
    assert gs.supported_direct_gaps({"max_trailing_gap": 0, "min_valid_obs": 10}, 30) == [0]
    assert gs.supported_direct_gaps({"max_trailing_gap": 3, "min_valid_obs": 7}, 30) == [0, 1, 2, 3]
    assert gs.supported_direct_gaps({"max_trailing_gap": 3, "min_valid_obs": 8}, 30) == [0, 1, 2]


# ----------------------------------------------------------------------------- rollout

class _CVPredictor(object):
    """Stand-in model: constant velocity from the last two valid slots."""
    support = {"max_trailing_gap": 0, "min_valid_obs": 10}
    history_len = 10

    def __init__(self):
        self.seen = []

    def predict_xyxy(self, boxes, mask):
        self.seen.append(boxes.copy())
        return cxcywh_to_xyxy(2 * boxes[:, -1] - boxes[:, -2])


def test_rollout_feeds_back_predictions():
    fr = _track(50, v=(2.0, 1.5))
    hist = xyxy_to_cxcywh(np.array([fr[1 + k] for k in range(10)]))[None]
    pr = _CVPredictor()
    out = gs.predict_rollout(pr, hist, 5)
    p_cv, _ = gs.extrapolate_const_vel(hist, np.arange(1, 6), 1)
    np.testing.assert_allclose(out, p_cv, atol=1e-9)
    np.testing.assert_allclose(pr.seen[1][0, -1], out[0, 0])     # 2nd call's newest slot = 1st prediction
    assert len(pr.seen) == 5


# ----------------------------------------------------------------------------- metrics

def test_score_prefers_other_and_invalid():
    gt = np.array([[100.0, 100.0, 20.0, 40.0], [100.0, 100.0, 20.0, 40.0]])
    pred = np.array([[130.0, 100.0, 20.0, 40.0], [np.nan, 0, 0, 0]])     # shifted onto the neighbour; invalid
    neighbour = cxcywh_to_xyxy(np.array([131.0, 100.0, 20.0, 40.0]))
    others = np.full((2, 3, 4), np.nan)
    others[:, 0] = neighbour
    m = gs.score(pred, gt, others)
    assert m["prefers_other"].tolist() == [True, False]
    assert m["invalid"].tolist() == [False, True]
    assert m["iou"][1] == 0.0
    assert m["iou"][0] < 0.3


def test_other_boxes_excludes_own_identity():
    data = {"s": {1: _track(30), 2: _track(30, v=(-3.0, 0.0), seed=1)}}
    tables = gs.build_frame_tables(data)
    o = gs.other_boxes(tables, [("s", 1, 12)], 3)
    finite = o[0][np.all(np.isfinite(o[0]), axis=1)]
    np.testing.assert_allclose(finite, [data["s"][2][15]])


# ----------------------------------------------------------------------------- end to end, no future leakage

def _write_seq(root, name, tracks):
    d = os.path.join(root, name, "gt")
    os.makedirs(d)
    with open(os.path.join(d, "gt.txt"), "w") as f:
        for tid, fr in tracks.items():
            for t, b in sorted(fr.items()):
                f.write("{},{},{:.4f},{:.4f},{:.4f},{:.4f},1,1,1\n".format(t, tid, b[0], b[1], b[2] - b[0], b[3] - b[1]))
    return os.path.dirname(d)


def test_end_to_end_and_no_leakage(tmp_path):
    t1 = {1: _track(80, acc=(0.1, 0.05), wobble=3.0), 2: _track(80, v=(-2, 1), seed=3, wobble=2.0)}
    # same history, different future: every frame after 40 moved far away
    t2 = {k: dict(v) for k, v in t1.items()}
    for tid in t2:
        for f in t2[tid]:
            if f > 40:
                t2[tid][f] = t2[tid][f] + 500.0
    d1 = _write_seq(str(tmp_path / "a"), "seq", t1)
    d2 = _write_seq(str(tmp_path / "b"), "seq", t2)
    out1, out2 = str(tmp_path / "o1"), str(tmp_path / "o2")
    s1 = gs.main(["--seq_dirs", d1, "--out_dir", out1, "--max_gap", "8", "--bootstrap", "50"])
    gs.main(["--seq_dirs", d2, "--out_dir", out2, "--max_gap", "8", "--bootstrap", "50"])
    assert s1["samples"]["anchors"] == 2 * (80 - 9 - 9)
    for f in ("curves.csv", "summary.json", "report.md"):
        assert os.path.isfile(os.path.join(out1, f))
    # predictions for anchors a <= 40 only depend on frames <= 40: re-derive them directly
    data1, _ = gs.load_sequences([d1])
    data2, _ = gs.load_sequences([d2])
    anchors = [x for x in gs.enumerate_anchors(data1, 8) if x[2] <= 40]
    h1 = xyxy_to_cxcywh(gs.gather_boxes(data1, anchors, 8)[:, :10])
    h2 = xyxy_to_cxcywh(gs.gather_boxes(data2, anchors, 8)[:, :10])
    np.testing.assert_array_equal(h1, h2)
    X1 = np.array([gs.kf_states_track(data1["seq"][tid], [a])[a] for _, tid, a in anchors])
    X2 = np.array([gs.kf_states_track(data2["seq"][tid], [a])[a] for _, tid, a in anchors])
    np.testing.assert_array_equal(X1, X2)
    with open(os.path.join(out1, "summary.json")) as f:
        js = json.load(f)
    assert js["methods"] == ["last_obs", "const_vel", "const_vel3", "kalman_win", "kalman_track"]


# ----------------------------------------------------------------------------- gap-conditioned models (Person B)

def _hist_batch(n=6, a=12, G=8, seed=0):
    fr = [_track(40, acc=(0.3 * k, -0.2), wobble=2.0, seed=seed + k) for k in range(n)]
    full = np.array([[f[a - 9 + j] for j in range(10 + G + 1)] for f in fr])
    return xyxy_to_cxcywh(full)


def test_gap_conditioned_offsets_match_person_b_sampler():
    from motion_models import data as mdata
    full = _hist_batch(n=1)[0]                                    # (19, 4): frames a-9 .. a+9
    bank = mdata.TrackBank([full])
    for g in range(8):
        tgt = np.array([9 + g + 1])                               # target frame a+g+1
        hist, dt, valid, _, _ = mdata.sample_histories(bank, tgt, np.array([g + 1]), 10)
        np.testing.assert_array_equal(dt, gs.gap_conditioned_offsets(1, g))
        np.testing.assert_allclose(hist[0], full[:10])
        assert valid.all()


def test_gap_conditioned_cv_and_kf_agree_with_sweep_baselines():
    from motion_models.baselines import ConstantVelocity, OCSortKF
    full = _hist_batch()
    hist, G = full[:, :10], 8
    p_cv, _ = gs.extrapolate_const_vel(hist, np.arange(1, G + 2), 1)
    got = gs.predict_gap_conditioned(ConstantVelocity(), hist, G + 1)
    for g in range(G + 1):
        np.testing.assert_allclose(got[g], p_cv[:, g], atol=1e-9)
    # Person B's batched KF and this sweep's kalman_win are independent ports of the same tracker
    pk = xyxy_to_cxcywh(gs.kf_extrapolate(np.array([gs.kf_state_window(h) for h in cxcywh_to_xyxy(hist)]), G + 1))
    got = gs.predict_gap_conditioned(OCSortKF(), hist, G + 1)
    for g in range(G + 1):
        np.testing.assert_allclose(got[g], pk[:, g], rtol=1e-6, atol=1e-4)


def test_gap_conditioned_checkpoint_end_to_end(tmp_path):
    import torch
    from motion_models import MotionPredictor, data as mdata, nets
    cfg = {"arch": "mlp", "mode": "box", "K": 10, "hidden": 16, "seed": 0}
    torch.manual_seed(0)
    model = nets.build("mlp", 10, mdata.n_features("box"), mdata.n_outputs("box"), 16)
    stats = {"mu_x": np.zeros(6), "sd_x": np.ones(6), "mu_y": np.zeros(4), "sd_y": np.ones(4)}
    ck = str(tmp_path / "mlp.pt")
    MotionPredictor(model, cfg, stats).save(ck)
    assert gs.is_gap_conditioned_checkpoint(ck)
    d = _write_seq(str(tmp_path / "a"), "seq", {1: _track(60, wobble=2.0), 2: _track(60, v=(-2, 1), seed=3)})
    s = gs.main(["--seq_dirs", d, "--out_dir", str(tmp_path / "o"), "--max_gap", "5", "--bootstrap", "20",
                 "--model", "mlp=" + ck])
    assert s["learned_methods"] == ["mlp_gc"]
    assert s["models"]["mlp"]["direct_gaps"] == list(range(6))
    with open(os.path.join(str(tmp_path / "o"), "curves.csv")) as f:
        gaps = {int(r["gap"]) for r in __import__("csv").DictReader(f) if r["method"] == "mlp_gc"}
    assert gaps == set(range(6))
