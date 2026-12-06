"""
Tests for tools/analyze_association_headroom.py (diagnostic code only).

    python tests/test_association_headroom.py
"""
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tools"))

import analyze_association_headroom as H                                     # noqa: E402
from diag_direct_baselines import StubPredictor                              # noqa: E402
from trackers.ocsort_tracker.association import associate, iou_batch         # noqa: E402
from trackers.ocsort_tracker.ocsort import KalmanBoxTracker, OCSort          # noqa: E402


def _scene(rng, nd, nt, spread=60.0):
    base = rng.uniform(100, 800, (max(nd, nt), 2))
    def boxes(n, jit):
        c = base[:n] + rng.normal(0, jit, (n, 2))
        wh = rng.uniform(60, 120, (n, 2))
        return np.c_[c - wh / 2, c + wh / 2]
    dets = np.c_[boxes(nd, spread / 4), rng.uniform(0.6, 1.0, nd)]
    trks = np.c_[boxes(nt, spread / 4), np.zeros(nt)]
    vel = rng.normal(0, 1, (nt, 2)); vel /= np.linalg.norm(vel, axis=1, keepdims=True)
    prev = np.c_[boxes(nt, spread / 2), np.ones(nt)]
    prev[rng.random(nt) < 0.2] = -1                    # some tracks without k-previous observation
    return dets, trks, vel, prev


def _same(a, b):
    return all(np.array_equal(np.sort(x, axis=0) if x.ndim > 1 else np.sort(x), np.sort(y, axis=0) if y.ndim > 1 else np.sort(y))
               for x, y in zip(a, b))


def test_kalman_only_reproduces_associate_and_is_non_mutating():
    rng = np.random.default_rng(0)
    for trial in range(300):
        nd, nt = rng.integers(0, 9), rng.integers(1, 9)
        dets, trks, vel, prev = _scene(rng, nd, nt, spread=rng.uniform(5, 200))
        copies = [x.copy() for x in (dets, trks, vel, prev)]
        ref = associate(dets, trks, 0.3, vel, prev, 0.2)
        iou = iou_batch(dets, trks) if nd else np.zeros((0, nt))
        ocm = H.ocm_cost(dets, vel, prev, 0.2) if nd else np.zeros((0, nt))
        got = H.associate_sim(iou, ocm, 0.3)
        assert _same(ref, got), trial
        assert all(np.array_equal(c, x) for c, x in zip(copies, (dets, trks, vel, prev)))   # inputs untouched


def test_gru_only_equals_associate_on_substituted_boxes():
    rng = np.random.default_rng(1)
    for _ in range(100):
        dets, trks, vel, prev = _scene(rng, 6, 5)
        gru = trks.copy(); gru[:, :4] += rng.normal(0, 8, (5, 4))
        ref = associate(dets, gru, 0.3, vel, prev, 0.2)
        got = H.associate_sim(iou_batch(dets, gru), H.ocm_cost(dets, vel, prev, 0.2), 0.3)
        assert _same(ref, got)


def test_fused_similarity_and_ineligible_tracks():
    rng = np.random.default_rng(2)
    k, g = rng.random((4, 3)), rng.random((4, 3))
    k0 = k.copy()
    elig = np.array([True, False, True])
    s = H.fused_similarity(k, g, elig)
    assert np.allclose(s[:, 0], 0.5 * k[:, 0] + 0.5 * g[:, 0]) and np.allclose(s[:, 2], 0.5 * k[:, 2] + 0.5 * g[:, 2])
    assert np.array_equal(s[:, 1], k[:, 1])                   # GRU unavailable -> original Kalman similarity
    assert np.array_equal(k, k0)                              # non-mutating
    assert np.array_equal(H.fused_similarity(k, k, np.ones(3, bool)), k)
    assert np.array_equal(H.fused_similarity(k, g, np.zeros(3, bool)), k)


def test_global_assignment_resolves_competition():
    # both tracks prefer det 0 individually; Hungarian must give track 1 det 1
    sim = np.array([[0.9, 0.8], [0.0, 0.5]])                  # dets x trks
    m, ud, ut = H.associate_sim(sim, np.zeros_like(sim), 0.3)
    assert sorted(map(tuple, m.tolist())) == [(0, 0), (1, 1)]
    # per-track top-1 for track 1 is det 0 (ranking differs from assignment)
    assert int(np.argmax(sim[:, 1])) == 0
    # post-assignment threshold applies to the similarity actually used
    m, ud, ut = H.associate_sim(np.array([[0.29]]), np.zeros((1, 1)), 0.3)
    assert len(m) == 0 and ut.tolist() == [0]


def test_gap_and_history_counts_match_tracker_timing():
    trk = KalmanBoxTracker(np.array([0, 0, 10, 20, 0.9]))
    trk.gru_birth_obs = np.array([0, 0, 10, 20, 0.9])
    from trackers.ocsort_gru.history import track_window
    pattern = [1, 1, 0, 0, 0, 1, 1, 1, 0]                    # observed (1) / missed (0) per frame
    missing_run = 0
    for obs in pattern:
        trk.predict()                                         # association happens after predict()
        assert trk.time_since_update - 1 == missing_run      # gap = consecutive missing frames before now
        _, mask = track_window(trk, 10)
        assert mask.sum() == 1 + sum(pattern[:trk.age - 1])  # birth + matched frames inside the window
        if obs:
            trk.update(np.array([0, 0, 10, 20, 0.9])); missing_run = 0
        else:
            trk.update(None); missing_run += 1
    assert H.reason_of(1, 10) == "eligible" and H.reason_of(1, 9) == "insufficient_history"
    assert H.reason_of(2, 10) == "gap" and H.reason_of(4, 3) == "gap"       # gap takes precedence
    assert [H.gap_bin(g) for g in (1, 2, 3, 4, 5, 6, 10, 11, 30)] == ["1", "2", "3", "4-5", "4-5", "6-10", "6-10", ">10", ">10"]
    assert [H.hist_bin(n) for n in (1, 2, 3, 5, 6, 9, 10)] == ["1-2", "1-2", "3-5", "3-5", "6-9", "6-9", ">=10"]


def test_recoverability_classification():
    c = H.classify_error
    assert c("correct", "ok", "available", False) == "" and c("unmatched_ok", "ok", "no_detection", False) == ""
    assert c("missed", "unknown", "na", False) == "E"
    assert c("missed", "ok", "ambiguous_label", False) == "E"
    assert c("missed", "superseded", "available", True) == "D" and c("wrong_det", "switched", "available", False) == "D"
    assert c("wrong_det", "ok", "not_annotated", False) == "A0"
    assert c("wrong_det", "ok", "no_detection", False) == "A1"
    assert c("wrong_det", "ok", "low_score_only", False) == "A2"
    assert c("missed", "ok", "available", True) == "C" and c("wrong_det", "ok", "available", True) == "C"
    assert c("missed", "ok", "available", False) == "B"


def _synthetic(n_frames=60, seed=0):
    rng = np.random.default_rng(seed)
    dets, gt = {}, {}
    pos = np.array([[100., 100], [300, 120], [320, 140], [600, 400]])
    vel = np.array([[4., 1], [-3, 2], [3, -1], [0, 5]])
    for f in range(1, n_frames + 1):
        pos += vel + rng.normal(0, 1, pos.shape)
        b = np.c_[pos - [30, 60], pos + [30, 60]]
        gt[f] = (b.copy(), np.arange(4))
        keep = rng.random(4) > 0.15
        d = b[keep] + rng.normal(0, 2, (keep.sum(), 4))
        dets[f] = np.c_[d, rng.uniform(0.65, 0.99, keep.sum())]
    return dets, gt


class _T:
    track_thresh, iou_thresh, asso, deltat, inertia, use_byte, min_box_area = 0.6, 0.3, "iou", 3, 0.2, False, 100


def _run(drive, dets, gt):
    P = {"Gs": StubPredictor("const_vel"), "Gn": StubPredictor("last_obs")}
    trk = H.make_tracker(drive, P, _T)
    return H.run_sequence(drive, trk, dets, gt, (1000, 1000), (1000, 1000), _T)


def test_driver_replay_outputs_unchanged_and_no_future_gt():
    dets, gt = _synthetic()
    rows, res = _run("ocsort", dets, gt)                       # replay assertion runs every frame
    plain = OCSort(det_thresh=0.6, iou_threshold=0.3, asso_func="iou", delta_t=3, inertia=0.2, use_byte=False)
    for (f, tl, ids) in res:
        out = plain.update(dets[f].copy(), (1000, 1000), (1000, 1000))
        ref = [(list(t[:4]), t[4]) for t in out if (t[2] - t[0]) * (t[3] - t[1]) > 100]
        assert [i for _, i in ref] == ids and np.allclose([r for r, _ in ref], [[a, b, a + c, b + d] for a, b, c, d in tl])
    for drive in ("std", "noise"):                             # GRU-only driving: replay of Gs / Gn asserted
        _run(drive, dets, gt)
    # rows of frames <= 30 must not depend on GT of later frames
    gt2 = {f: ((v[0] + 500.0, v[1] + 7) if f > 30 else v) for f, v in gt.items()}
    rows2, _ = _run("ocsort", dets, gt2)
    fi = H.ROW_COLS.index("frame")
    a = [r for r in rows if r[fi] <= 30]
    b = [r for r in rows2 if r[fi] <= 30]
    assert len(a) == len(b) and np.allclose(np.array(a, float), np.array(b, float), equal_nan=True)
    # labels align with predictions: on this clean synthetic scene, most known rows are correct under K
    R = np.array(rows, float)
    known = R[:, H.ROW_COLS.index("out_K")] != 4
    assert (R[known, H.ROW_COLS.index("out_K")] == 0).mean() > 0.8


def test_error_onsets_count_episodes_once():
    R = {"seq": np.zeros(7), "track_id": np.array([1, 1, 1, 1, 2, 2, 1.]), "frame": np.array([1, 2, 3, 4, 1, 2, 6.])}
    err = np.array([0, 1, 1, 0, 1, 1, 1], bool)
    on = H.error_onsets(R, err)
    assert on.tolist() == [False, True, False, False, True, False, True]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
