"""
Multi-step occlusion (gap) sweep: how well does each motion model extrapolate a
track across g consecutive missed detections, g = 0 .. max_gap (default 30)?
Person C task: "does the GRU beat the Kalman filter under occlusion?"

    python -m gru_motion.eval_gap_sweep \
        --model gru_noise=gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt \
        --model gru_gap=gru_runs/gap_aware/noise_v1_seed0_a40/best.pt \
        --out_dir gru_runs/evaluations/gap_sweep_clean
    python tools/plot_gap_sweep.py gru_runs/evaluations/gap_sweep_clean

Samples (one fixed set, shared by every gap)
--------------------------------------------
An anchor is (seq, id, a) on a holdout sequence of the split config (never the
official validation split) such that the GT box of that identity exists at
EVERY frame a-L+1 .. a+max_gap+1 (L = 10). The history is the GT at
a-L+1 .. a. For gap g the target is the GT box at t = a+g+1; frames a+1 .. a+g
are simulated missed detections and are hidden from every method. So
horizon = frames since the last observation = g+1, which equals OC-SORT's
`time_since_update` when it associates frame t. All gaps are scored on the same
anchors, so the curves differ only by horizon, not by sample selection.
Anchors are taken where a % anchor_stride == 0. With --history_noise the
history boxes (not the targets) get the detector-like jitter used in training,
drawn once with a fixed seed; every method sees the same noisy history.

Methods (b_k = history box at frame k, cxcywh)
----------------------------------------------
last_obs      pred = b_a for every gap.
const_vel     pred = b_a + (g+1) (b_a - b_{a-1}); w, h floored at 1 px.
const_vel3    as const_vel with velocity (b_a - b_{a-3}) / 3 (OC-SORT's delta_t = 3).
kalman_win    OC-SORT's KalmanBoxTracker (unmodified) born at b_{a-9}, then
              predict/update over b_{a-8} .. b_a: the same 10 frames the GRU
              gets. Across the gap OC-SORT calls predict() every frame and
              update(None), which leaves the state unchanged, so the
              prediction for a+k is k guarded steps x <- F x (the guard zeroes
              the scale velocity when it would make the area <= 0). Verified
              against the real tracker object in tests/test_gap_sweep.py.
kalman_track  the same filter run along the identity's whole GT track up to a
              (update(None) on unannotated frames, deleted after > 30 misses and
              re-born), i.e. the state the real tracker would have. Uses more
              history than the GRU.
<name>_direct a trained checkpoint queried once per gap with the last g slots
              of its 10-slot window masked (exactly how OCSortGRU builds the
              window), only for the gaps its inference_support allows
              (standard checkpoints: g = 0; gap-aware: g <= max_trailing_gap).
              In the tracker, larger gaps fall back to the Kalman filter.
<name>_ar     the same checkpoint rolled out autoregressively: predict a+1 from
              the full window, append the prediction as if observed, slide,
              repeat. Defined for every gap; this is the GRU's multi-step
              extrapolation without any Kalman fallback.

<name>_gc      a gap-conditioned checkpoint (motion_models.MotionPredictor,
              Person B's MLP/GRU): queried once per gap with the 10 history
              boxes all valid and each slot's frame offset to the target
              (dt = -(g+1) for the newest), so it predicts the target frame
              directly at every gap, with no rollout and no fallback.

--model accepts both formats; the checkpoint's own keys decide which: a dict
with cfg/stats/state is a MotionPredictor, anything else goes through
gru_motion.predictor.GRUBoxPredictor.

Metrics per (method, gap): IoU with the target (mean, median), fraction with
IoU < 0.3 (OC-SORT's association threshold), centre error / target height,
and the fraction whose prediction overlaps ANOTHER GT person in frame t more
than its own target (an ID-switch risk). Invalid boxes (none expected) score
IoU 0 and are counted.

Groupings
---------
all            every anchor.
sequence       per holdout sequence (the five sequences are the independent
               units; windows overlap heavily).
motion_hist    history only (no future frames): mean constant-velocity
               residual |c(k) - (2c(k-1) - c(k-2))| / h(k), k = a-7 .. a,
               split into tertiles over anchors: near_linear / mid / high_accel.
               Same label for an anchor at every gap.
motion_gap     DIAGNOSTIC, uses the hidden GT: mean acceleration
               |c(k+1) - 2c(k) + c(k-1)| / h(a) for k = a .. a+g, i.e. how
               non-linear the motion actually was during the occlusion.
               Tertile cut points are computed separately for each gap.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np

from .data import load_sequences, load_split_config
from .eval_offline import git_state, iou_xyxy
from .features import cxcywh_to_xyxy, xyxy_to_cxcywh

L = 10
MAX_AGE = 30                 # OC-SORT default max_age
ASSOC_IOU = 0.3              # OC-SORT default iou_threshold
REPORT_GAPS = (0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 30)
MOTION_HIST_LABELS = ("near_linear", "mid", "high_accel")
BASELINES = ("last_obs", "const_vel", "const_vel3", "kalman_win", "kalman_track")
REFERENCES = ("kalman_win", "kalman_track", "const_vel")


# ----------------------------------------------------------------------------- samples

def enumerate_anchors(data, max_gap, stride=1, history_len=L):
    """
    Sorted (seq, id, a) whose identity is annotated at every frame
    a-history_len+1 .. a+max_gap+1. Only consecutive runs of annotated frames
    qualify, so no anchor ever spans a real annotation gap.
    """
    out = []
    need_before, need_after = history_len - 1, max_gap + 1
    for seq in sorted(data):
        for tid in sorted(data[seq]):
            fr = np.array(sorted(data[seq][tid]))
            if len(fr) == 0:
                continue
            breaks = np.where(np.diff(fr) != 1)[0]
            starts = np.r_[fr[0], fr[breaks + 1]]
            ends = np.r_[fr[breaks], fr[-1]]
            for s, e in zip(starts, ends):
                for a in range(s + need_before, e - need_after + 1):
                    if a % stride == 0:
                        out.append((seq, tid, int(a)))
    return out


def gather_boxes(data, anchors, max_gap, history_len=L):
    """(N, history_len + max_gap + 1, 4) xyxy GT for frames a-L+1 .. a+max_gap+1."""
    T = history_len + max_gap + 1
    out = np.zeros((len(anchors), T, 4))
    for j, (s, tid, a) in enumerate(anchors):
        fr = data[s][tid]
        out[j] = [fr[a - history_len + 1 + k] for k in range(T)]
    return out


# ----------------------------------------------------------------------------- simple baselines

def extrapolate_const_vel(hist, horizons, k=1):
    """hist (N, L, 4) cxcywh -> (N, len(horizons), 4); velocity from the last k frames."""
    v = (hist[:, -1] - hist[:, -1 - k]) / float(k)
    h = np.asarray(horizons, dtype=np.float64)
    p = hist[:, -1][:, None, :] + h[None, :, None] * v[:, None, :]
    clipped = (p[..., 2] < 1) | (p[..., 3] < 1)
    p[..., 2:] = np.maximum(p[..., 2:], 1.0)
    return p, clipped


# ----------------------------------------------------------------------------- Kalman filter

def _kbt():
    from trackers.ocsort_tracker.ocsort import KalmanBoxTracker
    return KalmanBoxTracker


def kf_state_window(hist_xyxy):
    """State (7,) of OC-SORT's KalmanBoxTracker after birth at hist[0] and predict/update over hist[1:]."""
    KBT = _kbt()
    trk = KBT(np.r_[hist_xyxy[0], 1.0], delta_t=3)
    for b in hist_xyxy[1:]:
        trk.predict()
        trk.update(np.r_[b, 1.0])
    return np.asarray(trk.kf.x, dtype=np.float64).reshape(-1).copy()


def kf_states_track(frames, wanted):
    """
    Run OC-SORT's filter along one GT track ({frame: xyxy}) the way the tracker
    would, and return {frame: state (7,) right after that frame's update} for the
    frames in `wanted`. Unannotated frames -> update(None); deleted after more
    than MAX_AGE misses, re-born at the next observation.
    """
    KBT = _kbt()
    fs = sorted(frames)
    wanted = set(wanted)
    trk, out = None, {}
    for f in range(fs[0], fs[-1] + 1):
        if trk is not None:
            trk.predict()
            trk.update(np.r_[frames[f], 1.0] if f in frames else None)
            if trk.time_since_update > MAX_AGE:
                trk = None
        elif f in frames:
            trk = KBT(np.r_[frames[f], 1.0], delta_t=3)
        if f in wanted:
            out[f] = np.asarray(trk.kf.x, dtype=np.float64).reshape(-1).copy()
    return out


def kf_x_to_xyxy(X):
    """Vectorised ocsort.convert_x_to_bbox for states (..., 7). Non-finite where s*r <= 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.sqrt(X[..., 2] * X[..., 3])
        h = X[..., 2] / w
    return np.stack([X[..., 0] - w / 2., X[..., 1] - h / 2., X[..., 0] + w / 2., X[..., 1] + h / 2.], axis=-1)


def kf_extrapolate(X, steps):
    """
    States (N, 7) right after the last update -> (N, steps, 4) xyxy predictions
    for the next `steps` frames with no observations: exactly KalmanBoxTracker
    .predict() followed by .update(None), repeated (update(None) does not touch
    the state).
    """
    F = _kbt()._F
    X = np.array(X, dtype=np.float64, copy=True)
    out = np.zeros((len(X), steps, 4))
    for k in range(steps):
        X[(X[:, 6] + X[:, 2]) <= 0, 6] = 0.0
        X = X @ F.T
        out[:, k] = kf_x_to_xyxy(X)
    return out


# ----------------------------------------------------------------------------- learned models

def gap_windows(hist, g):
    """Window for target a+g+1 from history a-L+1..a: last g slots masked, earlier slots observed."""
    N, Lh, _ = hist.shape
    boxes = np.zeros_like(hist)
    mask = np.zeros((N, Lh))
    boxes[:, :Lh - g] = hist[:, g:]
    mask[:, :Lh - g] = 1.0
    return boxes, mask


def supported_direct_gaps(support, max_gap, history_len=L):
    """Gaps a checkpoint may be queried at directly (full-prefix windows only)."""
    return [g for g in range(max_gap + 1)
            if g <= support["max_trailing_gap"] and history_len - g >= support["min_valid_obs"]]


def predict_direct(predictor, hist, gaps):
    """{g: (N, 4) cxcywh} for each supported gap g."""
    out = {}
    for g in gaps:
        b, m = gap_windows(hist, g)
        out[g] = xyxy_to_cxcywh(predictor.predict_xyxy(b, m))
    return out


def gap_conditioned_offsets(n, g, history_len=L):
    """Frame offset of each history slot to the target a+g+1: slot k holds frame a-(L-1)+k."""
    return np.broadcast_to(np.arange(history_len, dtype=np.float64) - history_len - g, (n, history_len)).copy()


def predict_gap_conditioned(predictor, hist, steps):
    """{g: (N, 4) cxcywh} for g in 0..steps-1 from a predict(hist, dt, valid) model."""
    n, hl = hist.shape[:2]
    valid = np.ones((n, hl), bool)
    return {g: np.asarray(predictor.predict(hist.copy(), gap_conditioned_offsets(n, g, hl), valid), np.float64)
            for g in range(steps)}


def is_gap_conditioned_checkpoint(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return isinstance(ck, dict) and {"cfg", "stats", "state"} <= set(ck)


def predict_rollout(predictor, hist, steps):
    """Autoregressive (N, steps, 4) cxcywh: each prediction is appended to the window as an observation."""
    N, Lh, _ = hist.shape
    win = hist.copy()
    mask = np.ones((N, Lh))
    out = np.zeros((N, steps, 4))
    for k in range(steps):
        p = xyxy_to_cxcywh(predictor.predict_xyxy(win, mask))
        bad = ~np.all(np.isfinite(p), axis=1) | (p[:, 2] <= 0) | (p[:, 3] <= 0)
        if bad.any():                                  # keep the window valid; the bad rows still score as invalid
            p_feed = p.copy()
            p_feed[bad] = win[bad, -1]
        else:
            p_feed = p
        out[:, k] = p
        win = np.concatenate([win[:, 1:], p_feed[:, None]], axis=1)
    return out


# ----------------------------------------------------------------------------- metrics

def build_frame_tables(data):
    """{seq: (boxes (F+1, K, 4) xyxy NaN-padded, ids (F+1, K) -1-padded)} indexed by frame number."""
    tables = {}
    for s, tracks in data.items():
        per = {}
        for tid, fr in tracks.items():
            for f, b in fr.items():
                per.setdefault(f, []).append((tid, b))
        F = max(per)
        K = max(len(v) for v in per.values())
        boxes = np.full((F + 1, K, 4), np.nan)
        ids = np.full((F + 1, K), -1, dtype=np.int64)
        for f, v in per.items():
            for k, (tid, b) in enumerate(v):
                boxes[f, k] = b
                ids[f, k] = tid
        tables[s] = (boxes, ids)
    return tables


def other_boxes(tables, anchors, offset):
    """(N, K, 4) GT boxes of all OTHER identities at frame a+offset (NaN padded)."""
    K = max(t[0].shape[1] for t in tables.values())
    out = np.full((len(anchors), K, 4), np.nan)
    for j, (s, tid, a) in enumerate(anchors):
        boxes, ids = tables[s]
        f = a + offset
        if f < len(boxes):
            row = boxes[f].copy()
            row[ids[f] == tid] = np.nan
            out[j, :row.shape[0]] = row
    return out


def score(pred_c, gt_c, others_xyxy):
    """Per-sample metrics for predictions (N, 4) cxcywh against targets (N, 4) cxcywh."""
    valid = np.all(np.isfinite(pred_c), axis=1) & (pred_c[:, 2] > 0) & (pred_c[:, 3] > 0)
    pc = np.where(valid[:, None], pred_c, gt_c + 1e6)          # invalid -> far away (IoU 0), masked below
    px, gx = cxcywh_to_xyxy(pc), cxcywh_to_xyxy(gt_c)
    own = np.where(valid, iou_xyxy(px, gx), 0.0)
    with np.errstate(invalid="ignore"):
        oth = iou_xyxy(px[:, None, :], others_xyxy)
    oth = np.where(np.isfinite(oth), oth, -1.0)
    prefers_other = valid & (oth.max(axis=1, initial=-1.0) > own)
    ce = np.linalg.norm(pc[:, :2] - gt_c[:, :2], axis=1) / gt_c[:, 3]
    return {"iou": own, "center_norm": np.where(valid, ce, np.nan), "prefers_other": prefers_other,
            "invalid": ~valid}


def summarize(m, idx):
    n = int(idx.sum())
    if n == 0:
        return None
    iou = m["iou"][idx]
    ce = m["center_norm"][idx]
    return {"n": n, "iou_mean": float(iou.mean()), "iou_median": float(np.median(iou)),
            "iou_lt_0.3": float((iou < ASSOC_IOU).mean()), "iou_ge_0.5": float((iou >= 0.5).mean()),
            "center_norm_mean": float(np.nanmean(ce)) if np.isfinite(ce).any() else float("nan"),
            "center_norm_median": float(np.nanmedian(ce)) if np.isfinite(ce).any() else float("nan"),
            "prefers_other": float(m["prefers_other"][idx].mean()),
            "invalid": float(m["invalid"][idx].mean())}


def history_motion(hist):
    """Mean CV residual over the history, normalised by box height (history frames only)."""
    c, h = hist[..., :2], hist[..., 3]
    acc = np.linalg.norm(c[:, 2:] - (2 * c[:, 1:-1] - c[:, :-2]), axis=2) / h[:, 2:]
    return acc.mean(1)


def gap_motion(seq_c, g, history_len=L):
    """seq_c (N, T, 4) cxcywh for frames a-L+1..; mean |c(k+1)-2c(k)+c(k-1)|/h(a), k = a..a+g."""
    ia = history_len - 1
    c = seq_c[..., :2]
    ks = np.arange(ia, ia + g + 1)
    acc = np.linalg.norm(c[:, ks + 1] - 2 * c[:, ks] + c[:, ks - 1], axis=2)
    return acc.mean(1) / seq_c[:, ia, 3]


def tertiles(v, names):
    q = np.quantile(v, [1 / 3, 2 / 3])
    return np.where(v < q[0], names[0], np.where(v < q[1], names[1], names[2])), [float(q[0]), float(q[1])]


# ----------------------------------------------------------------------------- main

def parse_models(specs):
    out = []
    for s in specs or []:
        if "=" not in s:
            raise SystemExit("--model expects NAME=PATH, got {!r}".format(s))
        name, path = s.split("=", 1)
        if not name.replace("_", "").isalnum() or name in BASELINES:
            raise SystemExit("bad model name {!r}".format(name))
        out.append((name, path))
    if len({n for n, _ in out}) != len(out):
        raise SystemExit("duplicate --model names")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="trained checkpoint to evaluate (repeatable), e.g. gru_gap=gru_runs/.../best.pt")
    ap.add_argument("--split_config", default="configs/gru/dancetrack_split_v2.json")
    ap.add_argument("--data_root", default="datasets_gru/dancetrack_gt")
    ap.add_argument("--seq_dirs", nargs="*", default=None,
                    help="evaluate these sequence dirs (<dir>/gt/gt.txt) instead of the split's holdout")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_gap", type=int, default=30)
    ap.add_argument("--anchor_stride", type=int, default=1)
    ap.add_argument("--max_anchors", type=int, default=None, help="sanity runs only (seeded subset)")
    ap.add_argument("--no_rollout", action="store_true", help="skip <name>_ar autoregressive rollouts")
    ap.add_argument("--history_noise", default="none", help="noise preset from gru_motion.train.NOISE_PRESETS")
    ap.add_argument("--noise_seed", type=int, default=542)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    models = parse_models(args.model)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.exists(os.path.join(args.out_dir, "summary.json")) and not args.overwrite:
        sys.exit("{} already holds a sweep; pass --overwrite or choose another --out_dir".format(args.out_dir))
    if args.max_gap < 0 or args.anchor_stride < 1:
        sys.exit("--max_gap must be >= 0 and --anchor_stride >= 1")
    G, S = args.max_gap, args.max_gap + 1                 # gaps 0..G, horizons 1..S
    t0 = time.time()

    # ---- data ----------------------------------------------------------------
    split_info = None
    if args.seq_dirs:
        seq_dirs = list(args.seq_dirs)
    else:
        cfg, _, seq_dirs, split_sha = load_split_config(args.split_config, args.data_root)
        split_info = {"path": os.path.abspath(args.split_config), "sha256": split_sha,
                      "split_id": cfg.get("split_id")}
    data, _ = load_sequences(seq_dirs)
    anchors = enumerate_anchors(data, G, args.anchor_stride)
    if args.max_anchors and len(anchors) > args.max_anchors:
        keep = np.sort(np.random.default_rng(args.seed).choice(len(anchors), args.max_anchors, replace=False))
        anchors = [anchors[i] for i in keep]
    if not anchors:
        sys.exit("no anchors: no track has {} consecutive annotated frames".format(L + S))
    N = len(anchors)
    seqs = np.array([s for s, _, _ in anchors])
    seq_names = sorted(set(seqs.tolist()))
    full_xyxy = gather_boxes(data, anchors, G)            # (N, L+S, 4) clean GT
    full_c = xyxy_to_cxcywh(full_xyxy)
    hist_c = full_c[:, :L].copy()
    gt_c = full_c[:, L:]                                  # (N, S, 4): target for gap g is gt_c[:, g]
    noise_cfg = None
    if args.history_noise != "none":
        from .augment import perturb_windows
        from .train import NOISE_PRESETS
        if args.history_noise not in NOISE_PRESETS:
            sys.exit("unknown --history_noise {!r}; choose from {}".format(args.history_noise, sorted(NOISE_PRESETS)))
        noise_cfg = NOISE_PRESETS[args.history_noise]
        hist_c = perturb_windows(hist_c, np.ones((N, L)), noise_cfg, np.random.default_rng([args.noise_seed, 7]))
    hist_xyxy = cxcywh_to_xyxy(hist_c)

    # ---- predictions: preds[method] = {g: (N, 4) cxcywh} -----------------------
    preds, notes, timing = {}, {}, {}
    horizons = np.arange(1, S + 1)
    preds["last_obs"] = {g: hist_c[:, -1].copy() for g in range(S)}
    for name, k in (("const_vel", 1), ("const_vel3", 3)):
        p, clipped = extrapolate_const_vel(hist_c, horizons, k)
        preds[name] = {g: p[:, g] for g in range(S)}
        notes[name + "_size_floored_frac_by_gap"] = clipped.mean(0).round(5).tolist()

    tk = time.time()
    Xw = np.array([kf_state_window(h) for h in hist_xyxy])
    pw = xyxy_to_cxcywh(kf_extrapolate(Xw, S))
    preds["kalman_win"] = {g: pw[:, g] for g in range(S)}
    timing["kalman_win"] = time.time() - tk

    tk = time.time()
    if noise_cfg is None:
        by_track = {}
        for j, (s, tid, a) in enumerate(anchors):
            by_track.setdefault((s, tid), []).append((j, a))
        Xt = np.zeros((N, 7))
        for (s, tid), lst in by_track.items():
            st = kf_states_track(data[s][tid], [a for _, a in lst])
            for j, a in lst:
                Xt[j] = st[a]
        pt = xyxy_to_cxcywh(kf_extrapolate(Xt, S))
        preds["kalman_track"] = {g: pt[:, g] for g in range(S)}
    else:
        notes["kalman_track"] = "skipped: whole-track history would be clean while the window history is noisy"
    timing["kalman_track"] = time.time() - tk

    model_meta, learned = {}, []
    if models:
        from .predictor import GRUBoxPredictor
    for name, path in models:
        if is_gap_conditioned_checkpoint(path):
            sys.path.insert(0, root)
            from motion_models import MotionPredictor
            pr = MotionPredictor.load(path, device=args.device)
            if pr.K != L:
                sys.exit("{}: K {} != {}".format(path, pr.K, L))
            tm = time.time()
            preds[name + "_gc"] = predict_gap_conditioned(pr, hist_c, S)
            timing[name + "_gc"] = time.time() - tm
            learned.append(name + "_gc")
            with open(path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            model_meta[name] = {"path": os.path.abspath(path), "sha256": sha, "format": "motion_models",
                                "num_params": int(sum(p.numel() for p in pr.model.parameters())),
                                "model_config": pr.cfg, "direct_gaps": list(range(S)),
                                "tag": "{} {} (Person B)".format(pr.cfg["arch"], pr.cfg["mode"])}
            continue
        pr = GRUBoxPredictor.from_checkpoint(path, device=args.device)
        if pr.history_len != L:
            sys.exit("{}: history_len {} != {}".format(path, pr.history_len, L))
        gaps = supported_direct_gaps(pr.support, G)
        tm = time.time()
        preds[name + "_direct"] = predict_direct(pr, hist_c, gaps)
        timing[name + "_direct"] = time.time() - tm
        learned.append(name + "_direct")
        if not args.no_rollout:
            tm = time.time()
            r = predict_rollout(pr, hist_c, S)
            preds[name + "_ar"] = {g: r[:, g] for g in range(S)}
            timing[name + "_ar"] = time.time() - tm
            learned.append(name + "_ar")
        m = pr.meta
        model_meta[name] = {"path": m["path"], "sha256": m["sha256"], "num_params": m["num_params"],
                            "model_config": m["model_config"], "inference_support": pr.support,
                            "direct_gaps": gaps,
                            "training_mode": (m["training_conditions"] or {}).get("training_mode"),
                            "tag": m["train_info"].get("tag"),
                            "weights_epoch": (m["train_info"].get("checkpoint") or {}).get("weights_epoch"),
                            "training_git_commit": m["train_info"].get("git_commit")}
    methods = list(preds)

    # ---- metrics ---------------------------------------------------------------
    tables = build_frame_tables(data)
    motion_hist_v = history_motion(full_c[:, :L])          # clean history: a property of the motion, not the noise
    motion_hist_lab, motion_hist_q = tertiles(motion_hist_v, MOTION_HIST_LABELS)
    rows, M = [], {}                                       # M[(method, g)] = per-sample metric arrays
    motion_gap_q = {}
    for g in range(S):
        others = other_boxes(tables, anchors, g + 1)
        gap_lab, motion_gap_q[g] = tertiles(gap_motion(full_c, g), MOTION_HIST_LABELS)
        groups = [("all", "all", np.ones(N, bool))]
        groups += [("sequence", s, seqs == s) for s in seq_names]
        groups += [("motion_hist", c, motion_hist_lab == c) for c in MOTION_HIST_LABELS]
        groups += [("motion_gap", c, gap_lab == c) for c in MOTION_HIST_LABELS]
        for meth in methods:
            if g not in preds[meth]:
                continue
            M[(meth, g)] = mt = score(preds[meth][g], gt_c[:, g], others)
            for gname, cat, idx in groups:
                sm = summarize(mt, idx)
                if sm is None:
                    continue
                rows.append(dict(grouping=gname, category=cat, method=meth, gap=g, horizon=g + 1,
                                 n_sequences=int(len(set(seqs[idx].tolist()))), **sm))

    # paired learned - reference differences per gap: per sequence, macro, sequence bootstrap
    rng = np.random.default_rng(args.seed)
    seq_masks = {s: seqs == s for s in seq_names}
    paired = []
    for meth in learned:
        for ref in REFERENCES:
            if ref not in preds:
                continue
            for g in sorted(preds[meth]):
                for key, better in (("iou_mean", 1), ("iou_lt_0.3", -1), ("prefers_other", -1)):
                    v = np.array([summarize(M[(meth, g)], seq_masks[s])[key] -
                                  summarize(M[(ref, g)], seq_masks[s])[key] for s in seq_names])
                    boots = v[rng.integers(0, len(v), size=(args.bootstrap, len(v)))].mean(1)
                    paired.append({"method": meth, "reference": ref, "gap": g, "metric": key,
                                   "macro_diff": float(v.mean()),
                                   "ci95_lo": float(np.percentile(boots, 2.5)),
                                   "ci95_hi": float(np.percentile(boots, 97.5)),
                                   "method_better_in": int((better * v > 0).sum()), "num_sequences": len(v),
                                   "per_sequence": json.dumps(dict(zip(seq_names, np.round(v, 5).tolist())))})

    # ---- outputs ---------------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    cols = ["grouping", "category", "method", "gap", "horizon", "n", "n_sequences", "iou_mean", "iou_median",
            "iou_lt_0.3", "iou_ge_0.5", "center_norm_mean", "center_norm_median", "prefers_other", "invalid"]
    with open(os.path.join(args.out_dir, "curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    if paired:
        with open(os.path.join(args.out_dir, "paired.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(paired[0]))
            w.writeheader()
            w.writerows(paired)
    summary = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable, "-m", "gru_motion.eval_gap_sweep"] + (argv or sys.argv[1:])),
        "code": git_state(root),
        "split": split_info, "sequences": seq_names,
        "samples": {"anchors": N, "per_sequence": {s: int(m.sum()) for s, m in seq_masks.items()},
                    "identities": len({(s, i) for s, i, _ in anchors}),
                    "max_gap": G, "anchor_stride": args.anchor_stride, "max_anchors": args.max_anchors,
                    "rule": "GT of one identity at every frame a-9 .. a+max_gap+1; target for gap g = GT at a+g+1"},
        "history_noise": None if noise_cfg is None else dict(noise_cfg.to_dict(), preset=args.history_noise,
                                                              seed=args.noise_seed),
        "models": model_meta, "methods": methods, "learned_methods": learned,
        "category_cut_points": {"motion_hist": motion_hist_q, "motion_gap_by_gap": motion_gap_q},
        "notes": notes, "timing_seconds": timing, "methods_doc": __doc__,
        "runtime_seconds": time.time() - t0,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_report(os.path.join(args.out_dir, "report.md"), summary, rows, paired, G)
    print("gap sweep: {} anchors ({}), gaps 0..{}, {} methods in {:.1f}s -> {}".format(
        N, summary["samples"]["per_sequence"], G, len(methods), time.time() - t0, args.out_dir))
    return summary


def write_report(path, S, rows, paired, G):
    gaps = [g for g in REPORT_GAPS if g <= G]
    methods = S["methods"]
    idx = {(r["grouping"], r["category"], r["method"], r["gap"]): r for r in rows}
    L_ = ["# Gap sweep: multi-step prediction across missed detections", "",
          "Anchors: {} ({} identities) on {}. History noise: {}.".format(
              S["samples"]["anchors"], S["samples"]["identities"], ", ".join(S["sequences"]),
              (S["history_noise"] or {}).get("preset", "none")),
          "Gap g = missed frames; target = GT at a+g+1 (horizon g+1). Same anchors at every gap. "
          "`-` = method not defined at that gap (direct queries outside the checkpoint's support).", ""]
    for name, m in S["models"].items():
        if m.get("format") == "motion_models":
            c = m["model_config"]
            L_.append("- `{}`: {} ({}, gap-conditioned: noise {}, occ_p {}, seed {}), every gap".format(
                name, os.path.relpath(m["path"]), m["tag"], c.get("noise"), c.get("occ_p"), c.get("seed")))
            continue
        L_.append("- `{}`: {} ({}, tag `{}`, epoch {}), direct gaps {}".format(
            name, os.path.relpath(m["path"]), m["training_mode"], m["tag"], m["weights_epoch"], m["direct_gaps"]))
    L_.append("")
    for gname, cat, title in (("all", "all", "All anchors"),
                              ("motion_hist", "near_linear", "Near-linear history (lowest CV-residual tertile)"),
                              ("motion_hist", "high_accel", "High-acceleration history (highest tertile)"),
                              ("motion_gap", "high_accel", "DIAGNOSTIC: most non-linear motion during the gap")):
        for key, label in (("iou_mean", "mean IoU (higher is better)"),
                           ("iou_lt_0.3", "fraction IoU < 0.3 (lower is better)")):
            L_ += ["## {} - {}".format(title, label), "",
                   "| method | " + " | ".join("g={}".format(g) for g in gaps) + " |",
                   "|---|" + "---|" * len(gaps)]
            for m in methods:
                cells = []
                for g in gaps:
                    r = idx.get((gname, cat, m, g))
                    cells.append("-" if r is None else "{:.3f}".format(r[key]))
                L_.append("| {} | {} |".format(m, " | ".join(cells)))
            L_.append("")
    if paired:
        L_ += ["## Learned minus Kalman (window): mean IoU, macro over sequences [95% sequence bootstrap]", "",
               "| method | gap | diff | CI | better in |", "|---|---|---|---|---|"]
        for p in paired:
            if p["reference"] == "kalman_win" and p["metric"] == "iou_mean" and p["gap"] in gaps:
                L_.append("| {} | {} | {:+.4f} | [{:+.4f}, {:+.4f}] | {}/{} |".format(
                    p["method"], p["gap"], p["macro_diff"], p["ci95_lo"], p["ci95_hi"],
                    p["method_better_in"], p["num_sequences"]))
        L_.append("")
    L_ += ["Cut points: motion_hist tertiles {}.".format(S["category_cut_points"]["motion_hist"]), ""]
    with open(path, "w") as f:
        f.write("\n".join(L_))


if __name__ == "__main__":
    main()
