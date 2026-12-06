"""
DIAGNOSTIC (separate from the primary benchmark): first-round association
proposals of Kalman, standard GRU and noise-augmented GRU, evaluated from the
SAME frozen tracker state in every frame.

The tracker is driven by one model (--drive std|noise) exactly as the primary
run (OCSortGRU, OC-SORT defaults); its outputs are verified byte-identical to
the primary run's result files. In every frame, before association, three
first-stage box sets are formed for the same tracks:
  kalman  trk.history[-1] (the unmodified Kalman predict of this frame)
  std     standard GRU on eligible rows, Kalman elsewhere
  noise   noise-augmented GRU on eligible rows, Kalman elsewhere
Eligibility (full 10-frame history, previous frame observed) is computed once
and is identical for both GRUs (identical inference support). OC-SORT's
first-round `associate` (IoU + OCM, unmodified) is run on each set with the
same detections, velocities and k-previous observations; only the driving
model's result is returned to the tracker. Counterfactual proposals are never
propagated, so downstream divergence is NOT simulated.

Correctness (val GT, ANALYSIS ONLY): detections are labelled with the GT id
they overlap at IoU >= 0.5 (greedy one-to-one); a track carries the GT id of
its most recent observation. Per track row and proposal:
  correct        matched to the detection labelled with the track's GT id
  wrong_det      matched to a different detection
  missed         unmatched although a detection with its GT id exists
  unmatched_ok   unmatched and no detection with its GT id exists
Final stage (driving model only): after OCR etc., whether the track ended the
frame matched to the correct detection.

Factors per row (Part D), all from observations available before association:
track age, box height (last obs), detection score (last obs), detections in
frame, ambiguity (# detections with IoU > 0.3 to the Kalman box), recent speed
and turn angle (window boxes), box instability (mean |dlog w|+|dlog h| over
the window).

    python tools/diag_gru_pair_association.py --drive noise \
        --std_ckpt gru_runs/standard_v1/seed0_a40/best.pt \
        --noise_ckpt gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt \
        --primary YOLOX_outputs/eval_gru_noise_v1/eval_gru_noise_v1_val --out <dir>
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import trackers.ocsort_tracker.ocsort as O                                        # noqa: E402
from diag_gru_association import gt_labels, iou_mat                               # noqa: E402
from gru_motion import GRUBoxPredictor                                            # noqa: E402
from gru_motion.features import window_stats                                      # noqa: E402
from trackers.ocsort_gru import OCSortGRU                                         # noqa: E402
from trackers.ocsort_gru.history import track_window                              # noqa: E402
from utils.args import make_parser                                                # noqa: E402
from utils.utils import write_results_no_score                                    # noqa: E402
from yolox.exp import get_exp                                                     # noqa: E402

PROPOSALS = ("kalman", "std", "noise")
OUTCOMES = ("correct", "wrong_det", "missed", "unmatched_ok")
FACTOR_COLS = ("track_age", "box_h", "det_score", "num_dets", "ambiguity", "speed", "turn_deg", "instability")


class PairDiag(OCSortGRU):
    """Driving tracker; additionally records Kalman and alternative-GRU boxes for the same state."""
    alt_predictor = None

    def _predict_boxes(self):
        trks = super()._predict_boxes()
        n = len(self.trackers)
        kf = np.array([[*t.history[-1][0][:4], 0.0] for t in self.trackers]).reshape(-1, 5)
        L = self.policy["history_len"]
        boxes = np.zeros((n, L, 4)); masks = np.zeros((n, L))
        for i, t in enumerate(self.trackers):
            boxes[i], masks[i] = track_window(t, L)
        nv, tr = window_stats(masks) if n else (np.zeros(0), np.zeros(0))
        elig = (tr <= self.policy["max_trailing_gap"]) & (nv >= self.policy["min_valid_obs"])
        alt = kf.copy()
        if elig.any():
            p = self.alt_predictor.predict_xyxy(boxes[elig], masks[elig])
            ok = np.all(np.isfinite(p), 1) & (p[:, 2] > p[:, 0]) & (p[:, 3] > p[:, 1])
            idx = np.flatnonzero(elig)
            alt[idx[ok], :4] = p[ok]
        self._diag = {"kf": kf, "drive": trks.copy(), "alt": alt, "elig": elig, "boxes": boxes}
        return trks


def row_factors(trk, win, kf_box, dets):
    c, w, h = win[:, :2], win[:, 2], win[:, 3]
    step = np.linalg.norm(c[1:] - c[:-1], axis=1) / h[1:]
    d_old, d_new = c[-4] - c[-7], c[-1] - c[-4]
    no, nn = np.linalg.norm(d_old), np.linalg.norm(d_new)
    turn = np.degrees(np.arccos(np.clip(d_old @ d_new / max(no * nn, 1e-9), -1, 1))) \
        if (no > 0.03 * h[-1] and nn > 0.03 * h[-1]) else -1.0           # -1 = near static
    inst = float(np.mean(np.abs(np.diff(np.log(w))) + np.abs(np.diff(np.log(h)))))
    amb = int((iou_mat(kf_box[None, :4], dets[:, :4]) > 0.3).sum()) if len(dets) else 0
    return [trk.age, float(trk.last_observation[3] - trk.last_observation[1]), float(trk.last_observation[4]),
            len(dets), amb, float(step[-3:].mean()), float(turn), inst]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", choices=["std", "noise"], required=True)
    ap.add_argument("--std_ckpt", required=True)
    ap.add_argument("--noise_ckpt", required=True)
    ap.add_argument("--primary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp_file", default="exps/example/mot/yolox_dancetrack_val.py")
    ap.add_argument("--det_cache", default="dance_detections_cache/val")
    ap.add_argument("--gt_root", default="datasets/dancetrack/val")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    targs = make_parser().parse_args([])
    img_size = get_exp(a.exp_file, None).test_size
    P = {"std": GRUBoxPredictor.from_checkpoint(a.std_ckpt), "noise": GRUBoxPredictor.from_checkpoint(a.noise_ckpt)}
    assert P["std"].support == P["noise"].support, "inference support differs"
    alt_name = "noise" if a.drive == "std" else "std"
    PairDiag.alt_predictor = P[alt_name]

    orig = O.associate
    st = {}

    def wrapped(dets, trks, iou_threshold, velocities, previous_obs, vdc_weight):
        res = orig(dets, trks, iou_threshold, velocities, previous_obs, vdc_weight)
        trk = st["tracker"]
        D = trk._diag
        sets = {"kalman": D["kf"], a.drive: trks, alt_name: D["alt"]}
        assert np.array_equal(trks, D["drive"])
        match = {}
        for k in PROPOSALS:
            r = res if k == a.drive else orig(dets, sets[k], iou_threshold, velocities, previous_obs, vdc_weight)
            match[k] = {int(t): int(d) for d, t in r[0]}
        gtb, gti = st["gt"].get(st["frame"], (np.zeros((0, 4)), np.zeros(0, int)))
        dlab = gt_labels(dets[:, :4], gtb, gti)
        frame_rows = []
        for ti, t in enumerate(trk.trackers):
            tid = st["track_gt"].get(t.id)
            out = {}
            for k in PROPOSALS:
                d = match[k].get(ti)
                if tid is None:
                    out[k] = "unknown"
                elif d is not None:
                    out[k] = "correct" if dlab[d] == tid else "wrong_det"
                else:
                    out[k] = "missed" if np.any(dlab == tid) else "unmatched_ok"
            dec = {k: match[k].get(ti, -1) for k in PROPOSALS}
            frame_rows.append({"obj": t, "elig": bool(D["elig"][ti]), "gt": tid, "out": out, "dec": dec,
                               "fac": row_factors(t, D["boxes"][ti], D["kf"][ti], dets) if D["elig"][ti] else None})
        st["pending"] = (frame_rows, dets, dlab)
        return res

    O.associate = wrapped
    rows_all, per_seq, identical = [], {}, {}
    seq_index = {}
    for cache in sorted(glob.glob(os.path.join(a.det_cache, "dancetrack*.pt"))):
        seq = os.path.basename(cache)[:-3]
        seq_index[seq] = len(seq_index)
        c = torch.load(cache, weights_only=False)
        dets_all, img_hw = c["dets"], tuple(c["img_hw"])
        gt = np.loadtxt(os.path.join(a.gt_root, seq, "gt", "gt.txt"), delimiter=",", ndmin=2)
        gtf = {}
        for f in np.unique(gt[:, 0]).astype(int):
            r = gt[gt[:, 0] == f]
            gtf[f] = (np.c_[r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]], r[:, 1].astype(int))
        tracker = PairDiag(det_thresh=targs.track_thresh, predictor=P[a.drive], iou_threshold=targs.iou_thresh,
                           asso_func=targs.asso, delta_t=targs.deltat, inertia=targs.inertia, use_byte=targs.use_byte)
        st.update(tracker=tracker, gt=gtf, track_gt={}, pending=None)
        results = []
        for frame_id in sorted(dets_all):
            st["frame"], st["pending"] = frame_id, None
            o = dets_all[frame_id]
            online = tracker.update(None if o is None else o.clone(), img_hw, img_size)
            if st["pending"] is not None:
                frame_rows, dets, dlab = st["pending"]
                for r in frame_rows:
                    t = r["obj"]
                    final = "na"
                    if r["gt"] is not None:
                        if t.time_since_update == 0:
                            j = np.flatnonzero(np.all(np.isclose(dets[:, :4], t.last_observation[:4]), axis=1))
                            final = "correct" if len(j) and dlab[j[0]] == r["gt"] else "wrong_det"
                        else:
                            final = "missed" if np.any(dlab == r["gt"]) else "unmatched_ok"
                    rows_all.append([seq_index[seq], frame_id, int(r["elig"]), -1 if r["gt"] is None else r["gt"]]
                                    + [OUTCOMES.index(r["out"][k]) if r["out"][k] in OUTCOMES else -1 for k in PROPOSALS]
                                    + [r["dec"][k] for k in PROPOSALS]
                                    + [OUTCOMES.index(final) if final in OUTCOMES else -1]
                                    + (r["fac"] if r["fac"] is not None else [np.nan] * len(FACTOR_COLS)))
            gtb, gti = gtf.get(frame_id, (np.zeros((0, 4)), np.zeros(0, int)))
            obs = [t for t in tracker.trackers if t.time_since_update == 0]
            if obs:
                lab = gt_labels(np.array([t.last_observation[:4] for t in obs]), gtb, gti)
                for t, l in zip(obs, lab):
                    if l >= 0:
                        st["track_gt"][t.id] = int(l)
            tl, ids = [], []
            for t in online:
                tlwh = [t[0], t[1], t[2] - t[0], t[3] - t[1]]
                if tlwh[2] * tlwh[3] > targs.min_box_area:
                    tl.append(tlwh); ids.append(t[4])
            results.append((frame_id, tl, ids))
        rf = os.path.join(a.out, "tracks", seq + ".txt")
        os.makedirs(os.path.dirname(rf), exist_ok=True)
        write_results_no_score(rf, results)
        identical[seq] = open(rf, "rb").read() == open(os.path.join(a.primary, seq + ".txt"), "rb").read()
        print(seq, "rows", len(rows_all), "identical to primary:", identical[seq], flush=True)
    O.associate = orig
    cols = (["seq", "frame", "eligible", "track_gt"] + ["out_" + k for k in PROPOSALS] + ["dec_" + k for k in PROPOSALS]
            + ["final_drive"] + list(FACTOR_COLS))
    arr = np.array(rows_all, dtype=np.float64)
    np.savez_compressed(os.path.join(a.out, "rows.npz"), rows=arr, columns=np.array(cols),
                        sequences=np.array(sorted(seq_index, key=seq_index.get)), outcomes=np.array(OUTCOMES))
    json.dump({"doc": __doc__, "drive": a.drive, "alt": alt_name,
               "checkpoints": {k: {"path": p.meta["path"], "sha256": p.meta["sha256"]} for k, p in P.items()},
               "support": P["std"].support, "outputs_identical_to_primary": identical,
               "all_identical": all(identical.values()), "num_rows": len(arr), "columns": cols},
              open(os.path.join(a.out, "run_info.json"), "w"), indent=2)
    print("all outputs identical to primary:", all(identical.values()))


if __name__ == "__main__":
    main()
