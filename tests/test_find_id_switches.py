"""Tests for tools/find_id_switches.py (Person C ID-switch analysis)."""
import json
import os

import numpy as np
import pytest
import scipy.optimize  # noqa: F401  (must load before the numpy aliases below)

from tools import find_id_switches as fis

for _n, _t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _n):
        setattr(np, _n, _t)


def _box(cx, cy, w=40.0, h=100.0):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def _frames(rows):
    """rows: {frame: [(id, xyxy), ...]} -> load_mot format."""
    out = {}
    for f, lst in rows.items():
        if lst:
            out[f] = (np.array([i for i, _ in lst], np.int64), np.array([b for _, b in lst], float))
    return out


# ----------------------------------------------------------------------------- equivalence with TrackEval CLEAR

def _clear_metric():
    """The repo's vendored TrackEval CLEAR, loaded without trackeval/__init__.py (it imports a missing module)."""
    import sys
    import types
    try:
        from trackeval.metrics.clear import CLEAR
    except ImportError:
        for k in [k for k in sys.modules if k == "trackeval" or k.startswith("trackeval.")]:
            del sys.modules[k]
        pkg = types.ModuleType("trackeval")
        pkg.__path__ = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trackeval")]
        sys.modules["trackeval"] = pkg
        from trackeval.metrics.clear import CLEAR
    return CLEAR


def _trackeval_clear(gt, trk, T):
    CLEAR = _clear_metric()
    gids = sorted({int(i) for f in gt for i in gt[f][0]})
    tids = sorted({int(i) for f in trk for i in trk[f][0]})
    gm, tm = {g: k for k, g in enumerate(gids)}, {t: k for k, t in enumerate(tids)}
    data = {"num_timesteps": T, "num_gt_ids": len(gids), "num_tracker_ids": len(tids),
            "gt_ids": [], "tracker_ids": [], "similarity_scores": [],
            "num_gt_dets": sum(len(v[0]) for v in gt.values()),
            "num_tracker_dets": sum(len(v[0]) for v in trk.values())}
    for f in range(1, T + 1):
        g_ids, g_box = gt.get(f, (np.zeros(0, np.int64), np.zeros((0, 4))))
        t_ids, t_box = trk.get(f, (np.zeros(0, np.int64), np.zeros((0, 4))))
        data["gt_ids"].append(np.array([gm[int(i)] for i in g_ids], dtype=int))
        data["tracker_ids"].append(np.array([tm[int(i)] for i in t_ids], dtype=int))
        data["similarity_scores"].append(fis.iou_matrix(g_box, t_box))
    return CLEAR().eval_sequence(data)


def _random_scene(seed, T=120, n=6):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(100, 600, size=(n, 2))
    vel = rng.normal(0, 4, size=(n, 2))
    gt, trk = {}, {}
    tid = {i: i + 100 for i in range(n)}
    nxt = 200
    for f in range(1, T + 1):
        vel += rng.normal(0, 0.8, size=(n, 2))
        pos += vel
        if rng.random() < 0.04:                          # empty frame
            continue
        gl, tl = [], []
        for i in range(n):
            gl.append((i, _box(*pos[i])))
            if rng.random() < 0.15:                      # missed detection
                continue
            if rng.random() < 0.03:                      # tracker re-born with a new id
                tid[i] = nxt
                nxt += 1
            tl.append((tid[i], _box(*(pos[i] + rng.normal(0, 6, 2)))))
        if rng.random() < 0.05:                          # identity exchange
            a, b = rng.choice(n, 2, replace=False)
            tid[a], tid[b] = tid[b], tid[a]
        if rng.random() < 0.2:                           # false positive near someone
            tl.append((999, _box(*(pos[rng.integers(n)] + rng.normal(0, 25, 2)))))
        gt[f], trk[f] = gl, tl
    return _frames(gt), _frames(trk), T


@pytest.mark.parametrize("seed", range(8))
def test_idsw_counts_match_trackeval(seed):
    gt, trk, T = _random_scene(seed)
    _, events = fis.clear_match(gt, trk)
    ref = _trackeval_clear(gt, trk, T)
    assert len(events) == ref["IDSW"]
    assert ref["IDSW"] > 0


# ----------------------------------------------------------------------------- classification

def _run_scene(gt_rows, trk_rows):
    gt, trk = _frames(gt_rows), _frames(trk_rows)
    matches, events = fis.clear_match(gt, trk)
    gtt, first = fis.gt_tracks(gt), fis.track_first_frames(trk)
    for e in events:
        fis.enrich(e, "s", gt, gtt, matches, first, {}, [0.1, 0.2])
    return events


def test_swap_detected_for_both_identities():
    gt, trk = {}, {}
    for f in range(1, 31):
        a, b = _box(100 + 5 * f, 300), _box(300 - 5 * f, 300)          # the two cross at frame 20
        gt[f] = [(1, a), (2, b)]
        trk[f] = [(10, a), (20, b)] if f < 20 else [(20, a), (10, b)]
    ev = _run_scene(gt, trk)
    assert sorted((e["gt_id"], e["cause"]) for e in ev) == [(1, "swap"), (2, "swap")]
    assert len({e["frame"] for e in ev}) == 1 and 20 <= ev[0]["frame"] <= 23      # continuity bonus holds the pairing while boxes overlap
    assert all(e["frames_unmatched"] == 0 for e in ev)
    assert all(e["max_overlap"] > 0.5 for e in ev)


def test_rebirth_after_gap_and_takeover():
    gt, trk = {}, {}
    for f in range(1, 31):
        gt[f] = [(1, _box(100 + 2 * f, 300)), (2, _box(600, 300))]
        t = []
        if f < 10:
            t.append((10, _box(100 + 2 * f, 300)))
        elif f >= 14:
            t.append((11, _box(100 + 2 * f, 300)))              # new id after a 4-frame gap
        t.append((30 if f < 20 else 40, _box(600, 300)))        # GT 2: track 40 born at 20 -> rebirth
        trk[f] = t
    ev = sorted(_run_scene(gt, trk), key=lambda e: e["gt_id"])
    assert [(e["gt_id"], e["cause"], e["frames_unmatched"]) for e in ev] == [(1, "rebirth", 4), (2, "rebirth", 0)]

    # takeover: an older track that followed someone else latches onto GT 1
    gt, trk = {}, {}
    for f in range(1, 31):
        gt[f] = [(1, _box(100, 300))] + ([(2, _box(400, 300))] if f < 15 else [])
        trk[f] = ([(10, _box(100, 300))] if f < 15 else [(20, _box(100, 300))]) + \
                 ([(20, _box(400, 300))] if f < 15 else [])
    ev = _run_scene(gt, trk)
    assert [(e["gt_id"], e["cause"], e["other_gt"]) for e in ev] == [(1, "takeover", 2)]


def test_stolen():
    gt, trk = {}, {}
    for f in range(1, 21):
        a, b = _box(100, 300), _box(200, 300)
        gt[f] = [(1, a), (2, b)]
        trk[f] = [(10, a), (20, b)] if f < 10 else [(30, a), (10, b)]   # track 10 jumps to GT 2, 20 dies
    ev = {e["gt_id"]: e for e in _run_scene(gt, trk)}
    assert ev[1]["cause"] == "stolen" and ev[1]["other_gt"] == 2        # GT 1's track jumped onto GT 2
    assert ev[2]["cause"] == "takeover" and ev[2]["other_gt"] == 1      # GT 2 got the track that followed GT 1


# ----------------------------------------------------------------------------- pairing, motion

def test_pair_events():
    a = [{"seq": "s", "gt_id": 1, "frame": 50}, {"seq": "s", "gt_id": 1, "frame": 200}, {"seq": "s", "gt_id": 2, "frame": 50}]
    b = [{"seq": "s", "gt_id": 1, "frame": 55}, {"seq": "s", "gt_id": 3, "frame": 50}]
    fis.pair_events(a, b, 10)
    assert [e["status"] for e in a] == ["both", "fixed", "fixed"]
    assert [e["status"] for e in b] == ["both", "introduced"]
    assert a[0]["paired_frame"] == 55


def test_motion_value_linear_is_zero_and_needs_full_window():
    tr = {f: _box(100 + 3 * f, 200 + f) for f in range(1, 30)}
    assert fis.motion_value(tr, 20) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(fis.motion_value(tr, 5))
    del tr[15]
    assert np.isnan(fis.motion_value(tr, 20))


def test_gt_conf_zero_dropped(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,1,10,10,20,40,1,1,1\n1,2,50,10,20,40,0,1,1\n")
    gt = fis.load_mot(str(p), is_gt=True)
    assert gt[1][0].tolist() == [1]


# ----------------------------------------------------------------------------- end to end

def _write(path, rows):
    with open(path, "w") as fh:
        for f in sorted(rows):
            for i, b in rows[f]:
                fh.write("{},{},{:.1f},{:.1f},{:.1f},{:.1f},1,1,1\n".format(f, i, b[0], b[1], b[2] - b[0], b[3] - b[1]))


def test_end_to_end(tmp_path):
    gt_rows, a_rows, b_rows = {}, {}, {}
    for f in range(1, 46):
        x, y = _box(100 + 5 * f, 300), _box(300 - 5 * f, 300)
        gt_rows[f] = [(1, x), (2, y)]
        a_rows[f] = [(10, x), (20, y)] if f < 21 else [(20, x), (10, y)]       # A swaps at the crossing
        b_rows[f] = [(10, x)] + ([(20, y)] if f < 35 else [(21, y)])           # B: no swap, a later rebirth
    os.makedirs(tmp_path / "gt" / "seq" / "gt")
    _write(tmp_path / "gt" / "seq" / "gt" / "gt.txt", gt_rows)
    for name, rows in (("a", a_rows), ("b", b_rows)):
        os.makedirs(tmp_path / name)
        _write(tmp_path / name / "seq.txt", rows)
    te = tmp_path / "te.csv"
    te.write_text("seq,IDSW\nseq,2\nCOMBINED,2\n")
    out = str(tmp_path / "out")
    fis.main(["--gt_root", str(tmp_path / "gt"), "--run_a", str(tmp_path / "a"), "--run_b", str(tmp_path / "b"),
              "--out", out, "--num_examples", "2", "--trackeval_a", str(te)])
    S = json.load(open(os.path.join(out, "summary.json")))
    assert S["per_run"]["ocsort"]["idsw"] == 2 and S["per_run"]["gru"]["idsw"] == 1
    assert S["per_run"]["ocsort"]["trackeval_check"] == "match"
    assert S["per_sequence"]["seq"] == {"ocsort": 2, "gru": 1, "fixed": 2, "introduced": 1, "both": 0}
    pngs = os.listdir(os.path.join(out, "examples"))
    assert len(pngs) == 3 and all(p.endswith(".png") for p in pngs)
    assert os.path.isfile(os.path.join(out, "report.md")) and os.path.isfile(os.path.join(out, "events.csv"))
