"""
DIAGNOSTIC: association headroom - GRU/Kalman fusion vs. GRU eligibility.

Phase `run` (one driving tracker per call):
    python tools/analyze_association_headroom.py run --drive ocsort|std|noise --out <dir>/drive_<x>
Phase `aggregate`:
    python tools/analyze_association_headroom.py aggregate --out <dir>

The driving tracker (OC-SORT, or OCSortGRU with the standard / noise GRU) runs
normally on the cached YOLOX val detections with OC-SORT defaults; its result
files are verified byte-identical to the primary benchmark runs. In every frame
the state immediately before first-round association is frozen, and five
first-round strategies are evaluated on the SAME detections, velocities and
k-previous observations (OCM term computed once, identical for all):

  K    Kalman boxes (original OC-SORT)
  Gs   standard GRU substituted on eligible rows (existing direct method)
  Gn   noise-augmented GRU substituted on eligible rows
  Fs   similarity S = 0.5 IoU(K) + 0.5 IoU(Gs) on eligible rows, IoU(K) elsewhere
  Fn   same with the noise GRU
Each strategy uses OC-SORT's own matching logic with S in place of the IoU
matrix everywhere it appears (fast path gate, Hungarian cost -(S + OCM),
post-assignment S >= 0.3 filter). Eligibility = the checkpoints' (identical)
support: 10 valid observations in the window, previous frame observed.
Counterfactuals are NEVER fed back to the tracker.

Ground truth (val, retrospective analysis only; frame f uses only GT of frame f
and labels accumulated from frames < f):
  * first-round detections (score > det_thresh) are labelled with a GT id by
    greedy one-to-one IoU >= 0.5; a label is AMBIGUOUS if the detection also
    overlaps another GT box with IoU >= 0.5. Low-score detections
    (0.1 < score <= det_thresh, unused in round 1 since BYTE is off) are
    labelled separately.
  * a track's current identity = label of its most recent observation (set
    after that observation's frame); first identity = first such label.
    id_status: ok | unknown (no labelled observation / last obs unlabelled) |
    switched (current != first) | superseded (another live track with the same
    current identity was observed more recently).
Row outcomes per strategy: correct (matched to the detection with its
identity), wrong_det, missed (unmatched though that detection exists),
unmatched_ok (unmatched, no such detection). Errors = wrong_det + missed.

Recoverability of an error (mutually exclusive, in this order):
  E uncertain  identity unknown or correct-detection label ambiguous
  D identity   track identity already switched or superseded
  A no det     correct detection unavailable in round 1 (A0 object not
               annotated, A1 no detection > 0.1, A2 only a low-score detection)
  C taken      correct detection available but assigned to ANOTHER track
  B free       correct detection available and left unmatched
B and C are "potentially correctable by a better first-round box"; they are
further split by IoU(Kalman box, correct det): >= 0.3 (already passes the gate),
0.1-0.3 (moderate box change), < 0.1 (large change / recovery logic).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

STRATS = ("K", "Gs", "Gn", "Fs", "Fn")
OUT_CODES = ("correct", "wrong_det", "missed", "unmatched_ok", "na")
ID_STATUS = ("ok", "unknown", "switched", "superseded")
CORR_STATUS = ("available", "not_annotated", "no_detection", "low_score_only", "ambiguous_label")
REASONS = ("eligible", "gap", "insufficient_history")
GAP_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10, "6-10"), (11, 10 ** 9, ">10"))
HIST_BINS = ((1, 2, "1-2"), (3, 5, "3-5"), (6, 9, "6-9"))


# ----------------------------------------------------------------------------- matching

def ocm_cost(dets, velocities, previous_obs, vdc_weight):
    """OC-SORT's OCM term (dets x trks), exactly as in association.associate."""
    from trackers.ocsort_tracker.association import speed_direction_batch
    Y, X = speed_direction_batch(dets, previous_obs)
    iy, ix = velocities[:, 0][:, None], velocities[:, 1][:, None]
    cos = np.clip(ix * X + iy * Y, -1, 1)
    ang = (np.pi / 2.0 - np.abs(np.arccos(cos))) / np.pi
    valid = np.ones(previous_obs.shape[0])
    valid[previous_obs[:, 4] < 0] = 0
    return ((valid[:, None] * ang) * vdc_weight).T * dets[:, -1][:, None]


def associate_sim(sim, ocm, iou_threshold):
    """OC-SORT associate() with `sim` (dets x trks) in place of its IoU matrix; OCM passed in."""
    from trackers.ocsort_tracker.association import _filter_matches, linear_assignment
    nd, nt = sim.shape
    if nt == 0:
        return np.empty((0, 2), dtype=int), np.arange(nd), np.empty((0, 5), dtype=int)
    if min(sim.shape) > 0:
        a = (sim > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            mi = np.stack(np.where(a), axis=1)
        else:
            mi = linear_assignment(-(sim + ocm))
    else:
        mi = np.empty(shape=(0, 2))
    return _filter_matches(mi, sim, iou_threshold, nd, nt)


def fused_similarity(iou_k, iou_g, eligible, w=0.5):
    """S = w IoU_K + (1-w) IoU_G on eligible track columns, IoU_K elsewhere (copy)."""
    s = np.array(iou_k, dtype=np.float64, copy=True)
    e = np.asarray(eligible, bool)
    s[:, e] = w * iou_k[:, e] + (1 - w) * iou_g[:, e]
    return s


# ----------------------------------------------------------------------------- categories

def reason_of(time_since_update, num_valid, L=10):
    """Eligibility reason in the tracker's precedence: gap first, then history."""
    gap = int(time_since_update) - 1
    if gap > 0:
        return "gap"
    if num_valid < L:
        return "insufficient_history"
    return "eligible"


def gap_bin(gap):
    for lo, hi, name in GAP_BINS:
        if lo <= gap <= hi:
            return name
    return "0"


def hist_bin(nv):
    for lo, hi, name in HIST_BINS:
        if lo <= nv <= hi:
            return name
    return ">=10"


def classify_error(outcome, id_status, corr_status, corr_taken_by_other):
    """Recoverability class of a first-round error ('' if the row is not an error)."""
    if outcome not in ("wrong_det", "missed"):
        return ""
    if id_status == "unknown" or corr_status == "ambiguous_label":
        return "E"
    if id_status in ("switched", "superseded"):
        return "D"
    if corr_status != "available":
        return {"not_annotated": "A0", "no_detection": "A1", "low_score_only": "A2"}[corr_status]
    return "C" if corr_taken_by_other else "B"


# ----------------------------------------------------------------------------- GT labelling

def iou_mat(a, b):
    from trackers.ocsort_tracker.association import iou_batch
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    return iou_batch(np.asarray(a, float), np.asarray(b, float))


def label_dets(boxes, gtb, gti, thr=0.5):
    """Greedy one-to-one det->GT ids (-1 none) and ambiguity flags (another GT also >= thr)."""
    lab = -np.ones(len(boxes), dtype=int)
    amb = np.zeros(len(boxes), dtype=bool)
    m = iou_mat(boxes, gtb)
    if m.size:
        amb = (m >= thr).sum(1) >= 2
    m = m.copy()
    while m.size and m.max() >= thr:
        i, j = np.unravel_index(m.argmax(), m.shape)
        lab[i] = gti[j]
        m[i, :] = -1
        m[:, j] = -1
    return lab, amb


def scaled_dets(o, img_hw, img_size):
    """Replicates OCSort.update's detection preprocessing -> (N, 5) [x1,y1,x2,y2,score]."""
    o = o.cpu().numpy() if hasattr(o, "cpu") else np.asarray(o)
    if o.shape[1] == 5:
        scores, bb = o[:, 4], o[:, :4].copy()
    else:
        scores, bb = o[:, 4] * o[:, 5], o[:, :4].copy()
    scale = min(img_size[0] / float(img_hw[0]), img_size[1] / float(img_hw[1]))
    return np.concatenate([bb / scale, scores[:, None]], axis=1)


# ----------------------------------------------------------------------------- driving trackers

def make_tracker(drive, predictors, targs):
    from trackers.ocsort_gru import OCSortGRU
    from trackers.ocsort_gru.history import track_window
    from trackers.ocsort_tracker.ocsort import OCSort
    from gru_motion.features import window_stats
    base = OCSort if drive == "ocsort" else OCSortGRU

    class Diag(base):
        def _new_track(self, det):
            trk = super()._new_track(det)
            if not hasattr(trk, "gru_birth_obs"):
                trk.gru_birth_obs = np.array(det, dtype=np.float64)   # not read by OC-SORT itself
            return trk

        def _predict_boxes(self):
            trks = super()._predict_boxes()
            n, L = len(self.trackers), 10
            boxes, masks = np.zeros((n, L, 4)), np.zeros((n, L))
            for i, t in enumerate(self.trackers):
                boxes[i], masks[i] = track_window(t, L)
            nv, tr = window_stats(masks) if n else (np.zeros(0), np.zeros(0))
            elig = (tr == 0) & (nv >= L) if n else np.zeros(0, bool)
            kf = np.array([[*t.history[-1][0][:4], 0.0] for t in self.trackers]).reshape(-1, 5)
            sub = {}
            for k, p in predictors.items():
                s = kf.copy()
                if elig.any():
                    pr = p.predict_xyxy(boxes[elig], masks[elig])
                    ok = np.all(np.isfinite(pr), 1) & (pr[:, 2] > pr[:, 0]) & (pr[:, 3] > pr[:, 1])
                    idx = np.flatnonzero(elig)
                    s[idx[ok], :4] = pr[ok]
                sub[k] = s
            self._frozen = {"trks": trks.copy(), "kf": kf, "sub": sub, "elig": elig, "nv": nv,
                            "tsu": np.array([t.time_since_update for t in self.trackers]),
                            "lifetime": np.array([len(t.observations) + int(0 not in t.observations)
                                                  for t in self.trackers]),
                            "age": np.array([t.age for t in self.trackers]),
                            "ids": [t.id for t in self.trackers]}
            return trks

    kw = dict(det_thresh=targs.track_thresh, iou_threshold=targs.iou_thresh, asso_func=targs.asso,
              delta_t=targs.deltat, inertia=targs.inertia, use_byte=targs.use_byte)
    if drive == "ocsort":
        return Diag(**kw)
    return Diag(predictor=predictors[{"std": "Gs", "noise": "Gn"}[drive]], **kw)


ROW_COLS = (["seq", "frame", "track_id", "reason", "gap", "num_valid", "lifetime_obs", "age", "eligible",
             "id_status", "cur_gt", "corr_status", "corr_det", "num_dets", "n_cand_K"]
            + ["dec_" + s for s in STRATS] + ["out_" + s for s in STRATS] + ["taken_" + s for s in STRATS]
            + ["iou_corr_K", "iou_corr_Gs", "iou_corr_Gn", "iou_corr_last"]
            + ["top1_" + s for s in STRATS] + ["top1iou_K", "top1iou_Gs", "top1iou_Gn"]
            + ["topdiff_K_Gs", "topdiff_K_Gn", "fdom_Fs", "fdom_Fn", "final_drive"])


def run_sequence(drive, tracker, dets_by_frame, gtf, img_hw, img_size, targs, seq_idx=0):
    """Run one sequence; returns (rows list, results list). gtf: {frame: (boxes xyxy, ids)}."""
    import trackers.ocsort_tracker.ocsort as O
    orig = O.associate
    st = {"track_first": {}, "track_cur": {}, "track_last_seen": {}, "pending": None}
    drive_key = {"ocsort": "K", "std": "Gs", "noise": "Gn"}[drive]
    rows, results = [], []

    def wrapped(dets, trks, iou_threshold, velocities, previous_obs, vdc_weight):
        res = orig(dets, trks, iou_threshold, velocities, previous_obs, vdc_weight)
        F = tracker._frozen
        assert np.array_equal(trks, F["trks"])
        ocm = ocm_cost(dets, velocities, previous_obs, vdc_weight) if len(trks) and len(dets) else \
            np.zeros((len(dets), len(trks)))
        iou = {"K": iou_mat(dets[:, :4], F["kf"][:, :4]).reshape(len(dets), len(trks)),
               "Gs": iou_mat(dets[:, :4], F["sub"]["Gs"][:, :4]).reshape(len(dets), len(trks)),
               "Gn": iou_mat(dets[:, :4], F["sub"]["Gn"][:, :4]).reshape(len(dets), len(trks))}
        sims = {"K": iou["K"], "Gs": iou["Gs"], "Gn": iou["Gn"],
                "Fs": fused_similarity(iou["K"], iou["Gs"], F["elig"]),
                "Fn": fused_similarity(iou["K"], iou["Gn"], F["elig"])}
        match = {}
        for s in STRATS:
            m = associate_sim(sims[s], ocm, iou_threshold)
            match[s] = {int(t): int(d) for d, t in m[0]}
            if s == drive_key:      # the driving strategy must reproduce the real first round exactly
                assert {int(t): int(d) for d, t in res[0]} == match[s], "strategy replay mismatch"
        st["pending"] = (dets, iou, sims, ocm, match)
        return res

    O.associate = wrapped
    try:
        for frame_id in sorted(dets_by_frame):
            o = dets_by_frame[frame_id]
            st["pending"] = None
            all_dets = None if o is None else scaled_dets(o, img_hw, img_size)
            online = tracker.update(None if o is None else (o.clone() if hasattr(o, "clone") else o.copy()),
                                    img_hw, img_size)
            gtb, gti = gtf.get(frame_id, (np.zeros((0, 4)), np.zeros(0, int)))
            if st["pending"] is not None:
                dets, iou, sims, ocm, match = st["pending"]
                F = tracker._frozen
                hi_lab, hi_amb = label_dets(dets[:, :4], gtb, gti)
                lo = all_dets[(all_dets[:, 4] > 0.1) & (all_dets[:, 4] < targs.track_thresh)]
                lo_lab, _ = label_dets(lo[:, :4], gtb, gti)
                any_lab = set(label_dets(all_dets[all_dets[:, 4] > 0.1][:, :4], gtb, gti)[0].tolist())
                id_to_obj = {t.id: t for t in tracker.trackers}
                for ti, tid in enumerate(F["ids"]):
                    cur = st["track_cur"].get(tid)
                    first = st["track_first"].get(tid)
                    if cur is None:
                        ids_ = "unknown"
                    elif cur != first:
                        ids_ = "switched"
                    elif any(o2 != tid and st["track_cur"].get(o2) == cur and
                             st["track_last_seen"].get(o2, -1) > st["track_last_seen"].get(tid, -1)
                             for o2 in F["ids"]):
                        ids_ = "superseded"
                    else:
                        ids_ = "ok"
                    cd = -1
                    if cur is None:
                        cs = "na"
                    else:
                        hit = np.flatnonzero(hi_lab == cur)
                        if len(hit):
                            cd = int(hit[0])
                            cs = "ambiguous_label" if hi_amb[cd] else "available"
                        elif cur not in set(gti.tolist()):
                            cs = "not_annotated"
                        elif cur in set(lo_lab.tolist()):
                            cs = "low_score_only"
                        elif cur in any_lab:
                            cs = "low_score_only"
                        else:
                            cs = "no_detection"
                    outs, taken, decs = {}, {}, {}
                    for s in STRATS:
                        d = match[s].get(ti, -1)
                        decs[s] = d
                        owner = [t2 for t2, d2 in match[s].items() if d2 == cd and cd >= 0]
                        taken[s] = int(bool(owner) and owner[0] != ti)
                        if cur is None:
                            outs[s] = "na"
                        elif d >= 0:
                            outs[s] = "correct" if (cd >= 0 and d == cd) else "wrong_det"
                        else:
                            outs[s] = "missed" if cd >= 0 else "unmatched_ok"
                    # per-track candidate ranking (before global assignment)
                    def top(score):
                        col = score[:, ti]
                        return int(np.argmax(col)) if len(col) and col.max() > 0 else -1
                    top1 = {s: top(sims[s] + ocm) for s in STRATS}
                    top1iou = {s: top(iou[s]) for s in ("K", "Gs", "Gn")}
                    r1 = lambda t: -1 if cd < 0 else int(t == cd)
                    def fdom(fs, g):
                        if top1["K"] == top1[g] or top1["K"] < 0 or top1[g] < 0:
                            return 0
                        return 1 if top1[fs] == top1["K"] else 2 if top1[fs] == top1[g] else 3
                    tobj = id_to_obj.get(tid)
                    reason = reason_of(F["tsu"][ti], F["nv"][ti])
                    rows.append([seq_idx, frame_id, tid, REASONS.index(reason), int(F["tsu"][ti]) - 1, int(F["nv"][ti]),
                                 int(F["lifetime"][ti]), int(F["age"][ti]), int(F["elig"][ti]),
                                 ID_STATUS.index(ids_), -1 if cur is None else cur,
                                 CORR_STATUS.index(cs) if cs in CORR_STATUS else -1, cd, len(dets),
                                 int((iou["K"][:, ti] > 0.3).sum()) if len(dets) else 0]
                                + [decs[s] for s in STRATS] + [OUT_CODES.index(outs[s]) for s in STRATS]
                                + [taken[s] for s in STRATS]
                                + [iou[k][cd, ti] if cd >= 0 else np.nan for k in ("K", "Gs", "Gn")]
                                + [np.nan]       # iou_corr_last filled below
                                + [r1(top1[s]) for s in STRATS] + [r1(top1iou[k]) for k in ("K", "Gs", "Gn")]
                                + [int(top1iou["K"] != top1iou["Gs"]), int(top1iou["K"] != top1iou["Gn"]),
                                   fdom("Fs", "Gs"), fdom("Fn", "Gn"), -1])
                    rows[-1].append((tobj, ti, cd, dets))      # temporary, resolved after update()
                # final-stage outcome of the driver + IoU(last pre-update observation, correct det)
                for r in rows[-len(F["ids"]):] if F["ids"] else []:
                    tobj, ti, cd, dets_ = r.pop()
                    cur = r[ROW_COLS.index("cur_gt")]
                    if cur < 0 or tobj is None:
                        fin = OUT_CODES.index("na")
                    elif tobj.time_since_update == 0:
                        j = np.flatnonzero(np.all(np.isclose(dets_[:, :4], tobj.last_observation[:4]), axis=1))
                        fin = OUT_CODES.index("correct") if len(j) and cd >= 0 and j[0] == cd else OUT_CODES.index("wrong_det")
                    else:
                        fin = OUT_CODES.index("missed") if cd >= 0 else OUT_CODES.index("unmatched_ok")
                    r[ROW_COLS.index("final_drive")] = fin
                    prev = st.get("last_obs_pre", {}).get(r[2])
                    if prev is not None and cd >= 0:
                        r[ROW_COLS.index("iou_corr_last")] = float(iou_mat(prev[None, :4], dets_[cd:cd + 1, :4])[0, 0])
            # identities from THIS frame's observations become usable from the next frame on
            obs = [t for t in tracker.trackers if t.time_since_update == 0]
            if obs:
                lab, _ = label_dets(np.array([t.last_observation[:4] for t in obs]), gtb, gti)
                for t, l in zip(obs, lab):
                    st["track_last_seen"][t.id] = frame_id
                    if l >= 0:
                        st["track_cur"][t.id] = int(l)
                        st["track_first"].setdefault(t.id, int(l))
                    else:
                        st["track_cur"][t.id] = None
            st["last_obs_pre"] = {t.id: np.array(t.last_observation[:4], float) for t in tracker.trackers
                                  if t.last_observation.sum() >= 0}
            tl, ids = [], []
            for t in online:
                tlwh = [t[0], t[1], t[2] - t[0], t[3] - t[1]]
                if tlwh[2] * tlwh[3] > targs.min_box_area:
                    tl.append(tlwh); ids.append(t[4])
            results.append((frame_id, tl, ids))
    finally:
        O.associate = orig
    return rows, results


def cmd_run(a):
    import torch
    from gru_motion import GRUBoxPredictor
    from utils.args import make_parser
    from utils.utils import write_results_no_score
    from yolox.exp import get_exp
    os.makedirs(a.out, exist_ok=True)
    targs = make_parser().parse_args([])
    img_size = get_exp(a.exp_file, None).test_size
    P = {"Gs": GRUBoxPredictor.from_checkpoint(a.std_ckpt), "Gn": GRUBoxPredictor.from_checkpoint(a.noise_ckpt)}
    assert P["Gs"].support == P["Gn"].support and P["Gs"].support["min_valid_obs"] == 10 \
        and P["Gs"].support["max_trailing_gap"] == 0
    caches = sorted(glob.glob(os.path.join(a.det_cache, "dancetrack*.pt")))
    if a.seqs:
        caches = [c for c in caches if os.path.basename(c)[:-3] in a.seqs]
    seqs = [os.path.basename(c)[:-3] for c in caches]
    all_rows, identical = [], {}
    for si, cache in enumerate(caches):
        seq = seqs[si]
        c = torch.load(cache, weights_only=False)
        dets, img_hw = c["dets"], tuple(c["img_hw"])
        if a.max_frames:
            dets = {f: dets[f] for f in sorted(dets)[:a.max_frames]}
        gt = np.loadtxt(os.path.join(a.gt_root, seq, "gt", "gt.txt"), delimiter=",", ndmin=2)
        gtf = {}
        for f in np.unique(gt[:, 0]).astype(int):
            r = gt[gt[:, 0] == f]
            gtf[f] = (np.c_[r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]], r[:, 1].astype(int))
        tracker = make_tracker(a.drive, P, targs)
        rows, results = run_sequence(a.drive, tracker, dets, gtf, img_hw, img_size, targs, si)
        all_rows += rows
        rf = os.path.join(a.out, "tracks", seq + ".txt")
        os.makedirs(os.path.dirname(rf), exist_ok=True)
        write_results_no_score(rf, results)
        prim = os.path.join(a.primary, seq + ".txt")
        if a.max_frames:
            pl = open(prim).read().splitlines()
            identical[seq] = open(rf).read().splitlines() == [l for l in pl if int(l.split(",")[0]) <= max(dets)]
        else:
            identical[seq] = open(rf, "rb").read() == open(prim, "rb").read()
        print(seq, "rows", len(all_rows), "identical to primary:", identical[seq], flush=True)
    arr = np.array(all_rows, dtype=np.float64)
    np.savez_compressed(os.path.join(a.out, "rows.npz"), rows=arr, columns=np.array(ROW_COLS), sequences=np.array(seqs))
    json.dump({"drive": a.drive, "primary": a.primary, "outputs_identical_to_primary": identical,
               "all_identical": all(identical.values()), "num_rows": int(len(arr)), "max_frames": a.max_frames,
               "checkpoints": {k: {"path": p.meta["path"], "sha256": p.meta["sha256"]} for k, p in P.items()},
               "support": P["Gs"].support, "doc": __doc__},
              open(os.path.join(a.out, "run_info.json"), "w"), indent=2)
    print("all outputs identical to primary:", all(identical.values()))


# ----------------------------------------------------------------------------- aggregation

def load(d):
    z = np.load(os.path.join(d, "rows.npz"))
    return {c: z["rows"][:, i] for i, c in enumerate(z["columns"])}, list(z["sequences"])


def signflip(v, rng, n=100000):
    v = np.asarray(v, float)
    if not np.any(v):
        return 1.0
    s = rng.choice([-1.0, 1.0], size=(n, len(v)))
    return float((np.abs((s * v).mean(1)) >= abs(v.mean()) - 1e-12).mean())


def is_err(R, s):
    o = R["out_" + s]
    return (o == 1) | (o == 2)


def error_onsets(R, err):
    """True for the FIRST row of each run of consecutive-frame errors of one track (episode onset)."""
    order = np.lexsort((R["frame"], R["track_id"], R["seq"]))
    on = np.zeros(len(err), bool)
    prev_key, prev_frame, prev_err = None, None, False
    for i in order:
        key = (R["seq"][i], R["track_id"][i])
        cont = key == prev_key and R["frame"][i] == prev_frame + 1 and prev_err
        on[i] = err[i] and not cont
        prev_key, prev_frame, prev_err = key, R["frame"][i], err[i]
    return on


def cmd_aggregate(a):
    import csv
    rng = np.random.default_rng(0)
    out = a.out
    drives = [d for d in ("ocsort", "noise", "std") if os.path.isfile(os.path.join(out, "drive_" + d, "rows.npz"))]
    S = {"drives": drives, "per_drive": {}}
    fusion_rows, rank_rows, fb_rows, gap_rows, hist_rows, rec_rows, seq_rows = [], [], [], [], [], [], []
    for drv in drives:
        R, seqs = load(os.path.join(out, "drive_" + drv))
        info = json.load(open(os.path.join(out, "drive_" + drv, "run_info.json")))
        D = {"outputs_identical_to_primary": info["all_identical"], "rows": int(len(R["seq"]))}
        e = R["eligible"] == 1
        known = R["out_K"] != 4
        D["eligible_rows"] = int(e.sum())
        D["eligible_rows_known"] = int((e & known).sum())

        # ---- C: complementarity on eligible rows ------------------------------
        comp = {}
        for g in ("Gs", "Gn"):
            dk, dg = R["dec_K"], R["dec_" + g]
            ck, cg = R["out_K"] == 0, R["out_" + g] == 0
            m = e & known
            dis = m & (dk != dg)
            avail = m & (R["corr_status"] == 0)
            comp[g] = {
                "eligible_decisions_known": int(m.sum()),
                "same_decision_frac": float((dk[m] == dg[m]).mean()),
                "disagree": int(dis.sum()), "disagree_frac": float(dis.sum() / max(m.sum(), 1)),
                "K_correct_G_wrong": int((dis & ck & ~cg).sum()), "G_correct_K_wrong": int((dis & cg & ~ck).sum()),
                "both_wrong": int((dis & ~ck & ~cg).sum()),
                "unknown_rows_eligible": int((e & ~known).sum()),
                "error_rate_K_eligible": float(is_err(R, "K")[m].mean()),
                "error_rate_G_eligible": float(is_err(R, g)[m].mean()),
                "ranking": {
                    "rows_with_correct_available": int(avail.sum()),
                    "top1_iou_differs_K_vs_G": int(((R["topdiff_K_" + g] == 1) & m).sum()),
                    "top1_iou_differs_frac": float(((R["topdiff_K_" + g] == 1) & m).sum() / max(m.sum(), 1)),
                    "top1_acc_iou_K": float((R["top1iou_K"][avail] == 1).mean()),
                    "top1_acc_iou_G": float((R["top1iou_" + g][avail] == 1).mean()),
                    "top1_acc_score_K": float((R["top1_K"][avail] == 1).mean()),
                    "top1_acc_score_G": float((R["top1_" + g][avail] == 1).mean()),
                    "top1_acc_score_F": float((R["top1_F" + g[1]][avail] == 1).mean()),
                    "assign_acc_K": float((R["out_K"][avail] == 0).mean()),
                    "assign_acc_G": float((R["out_" + g][avail] == 0).mean()),
                    "assign_acc_F": float((R["out_F" + g[1]][avail] == 0).mean()),
                    "fused_winner_when_K_G_top1_differ": {
                        "rows": int((R["fdom_F" + g[1]][m] > 0).sum()),
                        "equals_K": int((R["fdom_F" + g[1]][m] == 1).sum()),
                        "equals_G": int((R["fdom_F" + g[1]][m] == 2).sum()),
                        "other": int((R["fdom_F" + g[1]][m] == 3).sum())}}}
            for cname, cm in (("n_cand_K<=1", R["n_cand_K"] <= 1), ("n_cand_K>=2", R["n_cand_K"] >= 2)):
                mm = m & cm
                comp[g]["by_" + cname] = {"rows": int(mm.sum()), "disagree": int((mm & (dk != dg)).sum()),
                                          "G_correct_K_wrong": int((mm & (dk != dg) & cg & ~ck).sum()),
                                          "K_correct_G_wrong": int((mm & (dk != dg) & ck & ~cg).sum())}
            rank_rows.append(dict({"drive": drv, "gru": g}, **{k: v for k, v in comp[g]["ranking"].items()
                                                               if not isinstance(v, dict)},
                                  **{"fused_eq_K": comp[g]["ranking"]["fused_winner_when_K_G_top1_differ"]["equals_K"],
                                     "fused_eq_G": comp[g]["ranking"]["fused_winner_when_K_G_top1_differ"]["equals_G"],
                                     "fused_other": comp[g]["ranking"]["fused_winner_when_K_G_top1_differ"]["other"]}))
        D["complementarity"] = comp

        # ---- D: fusion vs K and vs G (all rows: global assignment can move fallback rows too)
        fus = {}
        for f, g in (("Fs", "Gs"), ("Fn", "Gn")):
            for scope, msk in (("all_rows", known), ("eligible_rows", e & known),
                               ("ambiguous_eligible_n_cand>=2", e & known & (R["n_cand_K"] >= 2))):
                ck, cf, cg = R["out_K"] == 0, R["out_" + f] == 0, R["out_" + g] == 0
                rec = {"rows": int(msk.sum()),
                       "diff_from_K": int((msk & (R["dec_" + f] != R["dec_K"])).sum()),
                       "diff_from_G": int((msk & (R["dec_" + f] != R["dec_" + g])).sum()),
                       "K_wrong_fixed_by_F": int((msk & ~ck & cf).sum()),
                       "K_correct_broken_by_F": int((msk & ck & ~cf).sum()),
                       "G_wrong_fixed_by_F": int((msk & ~cg & cf).sum()),
                       "G_correct_broken_by_F": int((msk & cg & ~cf).sum()),
                       "correct_K": int((msk & ck).sum()), "correct_G": int((msk & cg).sum()),
                       "correct_F": int((msk & cf).sum()),
                       "errors_K": int((msk & is_err(R, "K")).sum()), "errors_G": int((msk & is_err(R, g)).sum()),
                       "errors_F": int((msk & is_err(R, f)).sum())}
                rec["net_F_minus_K"] = rec["correct_F"] - rec["correct_K"]
                rec["net_G_minus_K"] = rec["correct_G"] - rec["correct_K"]
                rec["net_F_minus_G"] = rec["correct_F"] - rec["correct_G"]
                rec["error_change_F_vs_K_pct"] = 100.0 * (rec["errors_F"] - rec["errors_K"]) / max(rec["errors_K"], 1)
                fus["{}_{}".format(f, scope)] = rec
                fusion_rows.append(dict({"drive": drv, "fusion": f, "scope": scope}, **rec))
            # per sequence (sequences = units)
            pf, pg = [], []
            for si, sname in enumerate(seqs):
                ms = known & (R["seq"] == si)
                nk = int((ms & (R["out_K"] == 0)).sum())
                pf.append(int((ms & (R["out_" + f] == 0)).sum()) - nk)
                pg.append(int((ms & (R["out_" + g] == 0)).sum()) - nk)
            fus[f + "_per_sequence"] = {"net_F_minus_K": dict(zip(seqs, pf)), "net_G_minus_K": dict(zip(seqs, pg)),
                                        "F_improved_seqs": int(sum(v > 0 for v in pf)),
                                        "F_worse_seqs": int(sum(v < 0 for v in pf)),
                                        "F_macro_mean": float(np.mean(pf)), "F_signflip_p": signflip(pf, rng),
                                        "G_improved_seqs": int(sum(v > 0 for v in pg)),
                                        "G_worse_seqs": int(sum(v < 0 for v in pg)),
                                        "G_macro_mean": float(np.mean(pg)), "G_signflip_p": signflip(pg, rng),
                                        "F_minus_G_signflip_p": signflip(np.array(pf) - np.array(pg), rng)}
        D["fusion"] = fus

        # ---- E: fallback distribution (driver's own first round; Kalman on fallback rows in every strategy)
        dk = {"ocsort": "K", "std": "Gs", "noise": "Gn"}[drv]
        err = is_err(R, dk) & known
        tot_err = int(err.sum())
        reason = np.array(REASONS)[R["reason"].astype(int)]
        corr_avail = R["corr_status"] == 0
        rec_cls = np.array([classify_error(OUT_CODES[int(o)], ID_STATUS[int(i)],
                                           CORR_STATUS[int(c)] if c >= 0 else "na", bool(t))
                            for o, i, c, t in zip(R["out_" + dk], R["id_status"], R["corr_status"], R["taken_" + dk])])
        correctable = np.isin(rec_cls, ["B", "C"])
        tot_corr = int(correctable.sum())
        # sensitivity: treat tracks that switched identity earlier as following their CURRENT identity
        rec_relaxed = np.array([classify_error(OUT_CODES[int(o)], "ok" if ID_STATUS[int(i)] == "switched" else ID_STATUS[int(i)],
                                               CORR_STATUS[int(c)] if c >= 0 else "na", bool(t))
                                for o, i, c, t in zip(R["out_" + dk], R["id_status"], R["corr_status"], R["taken_" + dk])])
        correctable_relaxed = np.isin(rec_relaxed, ["B", "C"])
        onset = error_onsets(R, err)
        tot_on = int(onset.sum())

        def cat_stats(msk, name, kind):
            n = int(msk.sum())
            kn = msk & known
            return {"drive": drv, "kind": kind, "category": name, "track_predictions": n,
                    "opportunities_known_identity": int(kn.sum()),
                    "correct": int((kn & (R["out_" + dk] == 0)).sum()),
                    "wrong_det": int((kn & (R["out_" + dk] == 1)).sum()),
                    "unmatched": int((kn & ((R["out_" + dk] == 2) | (R["out_" + dk] == 3))).sum()),
                    "unmatched_correct_available": int((kn & (R["out_" + dk] == 2)).sum()),
                    "errors": int((msk & err).sum()),
                    "error_rate": float((msk & err).sum() / max(kn.sum(), 1)),
                    "share_of_all_errors": float((msk & err).sum() / max(tot_err, 1)),
                    "correctable_B_C": int((msk & correctable).sum()),
                    "share_of_correctable": float((msk & correctable).sum() / max(tot_corr, 1)),
                    "B": int((msk & (rec_cls == "B")).sum()), "C": int((msk & (rec_cls == "C")).sum()),
                    "D": int((msk & (rec_cls == "D")).sum()),
                    "A": int((msk & np.isin(rec_cls, ["A0", "A1", "A2"])).sum()), "E": int((msk & (rec_cls == "E")).sum()),
                    "error_onsets": int((msk & onset).sum()),
                    "share_of_error_onsets": float((msk & onset).sum() / max(tot_on, 1)),
                    "correctable_onsets_B_C": int((msk & onset & correctable).sum()),
                    "share_of_correctable_onsets": float((msk & onset & correctable).sum() /
                                                         max((onset & correctable).sum(), 1))}

        for r in REASONS:
            fb_rows.append(cat_stats(reason == r, r, "reason"))
        gaps = R["gap"].astype(int)
        for lo, hi, nm in GAP_BINS:
            gap_rows.append(cat_stats((reason == "gap") & (gaps >= lo) & (gaps <= hi), nm, "gap"))
        for lo, hi, nm in GAP_BINS:
            for lname, lm in (("lifetime<10", R["lifetime_obs"] < 10), ("lifetime>=10", R["lifetime_obs"] >= 10)):
                gap_rows.append(cat_stats((reason == "gap") & (gaps >= lo) & (gaps <= hi) & lm, nm + "|" + lname,
                                          "gap_x_lifetime"))
        nv = R["num_valid"].astype(int)
        for lo, hi, nm in HIST_BINS:
            hist_rows.append(cat_stats((reason == "insufficient_history") & (nv >= lo) & (nv <= hi), nm,
                                       "window_valid_obs"))
        hist_rows.append(cat_stats((reason == "gap") & (R["lifetime_obs"] >= 10), ">=10 lifetime obs + recent gap",
                                   "window_valid_obs"))
        hist_rows.append(cat_stats((reason == "gap") & (R["lifetime_obs"] < 10), "<10 lifetime obs + recent gap",
                                   "window_valid_obs"))

        # ---- F: recoverability -------------------------------------------------
        iouk = R["iou_corr_K"]
        for r in REASONS + ("all",):
            msk = (reason == r) if r != "all" else np.ones(len(reason), bool)
            ce = msk & err
            row = {"drive": drv, "scope": r, "errors": int(ce.sum())}
            for cls in ("A0", "A1", "A2", "B", "C", "D", "E"):
                row[cls] = int((ce & (rec_cls == cls)).sum())
            for cls in ("B", "C"):
                cm = ce & (rec_cls == cls)
                row[cls + "_iouK>=0.3"] = int((cm & (iouk >= 0.3)).sum())
                row[cls + "_iouK_0.1-0.3"] = int((cm & (iouk >= 0.1) & (iouk < 0.3)).sum())
                row[cls + "_iouK<0.1"] = int((cm & (iouk < 0.1)).sum())
                il = R["iou_corr_last"]
                row[cls + "_ioulast>=0.3"] = int((cm & (il >= 0.3)).sum())
            row["final_correct_after_OCR_of_B_C"] = int((ce & correctable & (R["final_drive"] == 0)).sum())
            for cls in ("B", "C", "D"):
                row["relaxed_" + cls] = int((ce & (rec_relaxed == cls)).sum())
            row["relaxed_B_C_iouK>=0.3"] = int((ce & correctable_relaxed & (iouk >= 0.3)).sum())
            row["relaxed_B_C_iouK_0.1-0.3"] = int((ce & correctable_relaxed & (iouk >= 0.1) & (iouk < 0.3)).sum())
            row["relaxed_B_C_iouK<0.1"] = int((ce & correctable_relaxed & (iouk < 0.1)).sum())
            row["onsets"] = int((ce & onset).sum())
            for cls in ("A0", "A1", "A2", "B", "C", "D", "E"):
                row["onset_" + cls] = int((ce & onset & (rec_cls == cls)).sum())
            row["onset_relaxed_B_C"] = int((ce & onset & correctable_relaxed).sum())
            rec_rows.append(row)

        # ---- per-sequence summary --------------------------------------------
        for si, sname in enumerate(seqs):
            ms = R["seq"] == si
            kn = ms & known
            seq_rows.append({"drive": drv, "sequence": sname, "rows": int(ms.sum()), "known": int(kn.sum()),
                             "eligible": int((ms & e).sum()),
                             "errors_driver": int((ms & err).sum()),
                             "errors_fallback": int((ms & err & ~e).sum()),
                             "correctable_B_C": int((ms & correctable).sum()),
                             "correctable_gap": int((ms & correctable & (reason == "gap")).sum()),
                             "correctable_insufficient_history": int((ms & correctable & (reason == "insufficient_history")).sum()),
                             "correctable_eligible": int((ms & correctable & e).sum()),
                             "net_Fs_minus_K": int((kn & (R["out_Fs"] == 0)).sum() - (kn & (R["out_K"] == 0)).sum()),
                             "net_Fn_minus_K": int((kn & (R["out_Fn"] == 0)).sum() - (kn & (R["out_K"] == 0)).sum()),
                             "net_Gs_minus_K": int((kn & (R["out_Gs"] == 0)).sum() - (kn & (R["out_K"] == 0)).sum()),
                             "net_Gn_minus_K": int((kn & (R["out_Gn"] == 0)).sum() - (kn & (R["out_K"] == 0)).sum())})
        D["totals"] = {"driver_error_onsets": tot_on,
                       "driver_error_onsets_fallback_share": float((onset & ~e).sum() / max(tot_on, 1)),
                       "correctable_onsets_B_C": int((onset & correctable).sum()),
                       "correctable_onsets_by_reason": {r: int((onset & correctable & (reason == r)).sum())
                                                        for r in REASONS},
                       "correctable_relaxed_B_C": int(correctable_relaxed.sum()),
                       "correctable_relaxed_by_reason": {r: int((correctable_relaxed & (reason == r)).sum()) for r in REASONS},
                       "correctable_relaxed_onsets_by_reason": {r: int((onset & correctable_relaxed & (reason == r)).sum())
                                                                for r in REASONS},
                       "driver_errors": tot_err, "driver_errors_fallback": int((err & ~e).sum()),
                       "driver_errors_fallback_share": float((err & ~e).sum() / max(tot_err, 1)),
                       "correctable_B_C": tot_corr,
                       "correctable_by_reason": {r: int((correctable & (reason == r)).sum()) for r in REASONS},
                       "identity_status_counts": {s: int((R["id_status"] == i).sum()) for i, s in enumerate(ID_STATUS)}}
        S["per_drive"][drv] = D

    def wcsv(name, rows):
        if not rows:
            return
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    wcsv("fusion_comparison.csv", fusion_rows)
    wcsv("candidate_rankings.csv", rank_rows)
    wcsv("fallback_distribution.csv", fb_rows)
    wcsv("per_gap.csv", gap_rows)
    wcsv("per_history_length.csv", hist_rows)
    wcsv("recoverability.csv", rec_rows)
    wcsv("per_sequence.csv", seq_rows)
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(S, indent=1)[:200])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--drive", choices=["ocsort", "std", "noise"], required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--primary", required=True)
    r.add_argument("--std_ckpt", default="gru_runs/standard_v1/seed0_a40/best.pt")
    r.add_argument("--noise_ckpt", default="gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt")
    r.add_argument("--exp_file", default="exps/example/mot/yolox_dancetrack_val.py")
    r.add_argument("--det_cache", default="dance_detections_cache/val")
    r.add_argument("--gt_root", default="datasets/dancetrack/val")
    r.add_argument("--seqs", nargs="*", default=None)
    r.add_argument("--max_frames", type=int, default=None)
    g = sub.add_parser("aggregate")
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_aggregate(a)


if __name__ == "__main__":
    main()
