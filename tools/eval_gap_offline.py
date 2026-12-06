"""
Controlled offline evaluation of the gap-aware GRU on the five TRAIN-split
holdout sequences of split v2 (never the official validation split).

    python tools/eval_gap_offline.py --gap_ckpt gru_runs/gap_aware/noise_v1_seed0_a40/best.pt \
        --noise_ckpt gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt \
        --out_dir gru_runs/evaluations/gap_aware_v1_offline

Windows: every standard holdout window (target t and frames t-10..t-1 in GT,
one identity). For gap g in 0..3 the last g history slots are masked (mask 0,
slot positions kept); the last genuine observation is at t-1-g, horizon g+1.
Conditions: clean GT histories, and the fixed noise realisation used for
checkpoint selection (jitter_v1, seed 542; drawn once on the full windows,
then masked). Targets are always the clean GT box at t. Every method of a
(condition, gap) cell receives exactly the same observed boxes.

Methods
  kalman     OC-SORT's KalmanBoxTracker exactly as in the tracker: born at the
             first slot, then per frame predict(); update(box) if observed else
             update(None) (OC-SORT's unmatched path); final predict() -> t.
  last_obs   last genuine observation (reference)
  const_vel  b_last + h * (b_last - b_prev) from the last two observed slots
             (w, h floored at 1 px), h = horizon
  noise_gru  existing noise-augmented GRU - ONLY gap 0 (its support)
  gap_gru    new gap-aware GRU, gaps 0..3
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gru_motion.augment import BoxNoiseConfig, apply_trailing_gaps, holdout_rng, perturb_windows   # noqa: E402
from gru_motion.data import SamplingSpec, build_raw_windows, encode_raw, enumerate_samples, load_sequences, load_split_config  # noqa: E402
from gru_motion.eval_offline import git_state, history_features, iou_xyxy, tertile_labels, TURN_BINS          # noqa: E402
from gru_motion.features import cxcywh_to_xyxy, xyxy_to_cxcywh                                       # noqa: E402
from gru_motion.predictor import GRUBoxPredictor                                                     # noqa: E402
from trackers.ocsort_gru.tracker import effective_policy                                             # noqa: E402

GAPS = (0, 1, 2, 3)
KEYS = ("iou_mean", "iou_median", "iou_ge_0.5", "iou_ge_0.7", "center_norm_mean", "center_norm_median",
        "rel_w_mean", "rel_h_mean")


def kalman_gap_predict(hist_xyxy, mask):
    from trackers.ocsort_tracker.ocsort import KalmanBoxTracker
    trk = KalmanBoxTracker(np.r_[hist_xyxy[0], 1.0], delta_t=3)
    for b, m in zip(hist_xyxy[1:], mask[1:]):
        trk.predict()
        trk.update(np.r_[b, 1.0] if m > 0 else None)
    return trk.predict()[0]


def const_vel(hist, g):
    L = hist.shape[1]
    last, prev = hist[:, L - 1 - g], hist[:, L - 2 - g]
    p = last + (g + 1) * (last - prev)
    p[:, 2:] = np.maximum(p[:, 2:], 1.0)
    return p


def metrics(pred_c, gt_c):
    px, gx = cxcywh_to_xyxy(pred_c), cxcywh_to_xyxy(gt_c)
    iou = iou_xyxy(px, gx)
    cn = np.linalg.norm(pred_c[:, :2] - gt_c[:, :2], axis=1) / gt_c[:, 3]
    return {"iou": iou, "center_norm": cn, "rel_w": np.abs(pred_c[:, 2] - gt_c[:, 2]) / gt_c[:, 2],
            "rel_h": np.abs(pred_c[:, 3] - gt_c[:, 3]) / gt_c[:, 3]}


def summarize(M, idx=None):
    s = (lambda v: v) if idx is None else (lambda v: v[idx])
    i = s(M["iou"])
    return {"n": int(len(i)), "iou_mean": float(i.mean()), "iou_median": float(np.median(i)),
            "iou_ge_0.5": float((i >= 0.5).mean()), "iou_ge_0.7": float((i >= 0.7).mean()),
            "center_norm_mean": float(s(M["center_norm"]).mean()),
            "center_norm_median": float(np.median(s(M["center_norm"]))),
            "rel_w_mean": float(s(M["rel_w"]).mean()), "rel_h_mean": float(s(M["rel_h"]).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap_ckpt", required=True)
    ap.add_argument("--noise_ckpt", required=True)
    ap.add_argument("--split_config", default="configs/gru/dancetrack_split_v2.json")
    ap.add_argument("--data_root", default="datasets_gru/dancetrack_gt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--max_windows", type=int, default=None, help="sanity runs only")
    args = ap.parse_args(argv)
    if os.path.exists(os.path.join(args.out_dir, "summary.json")):
        sys.exit("{} already holds results".format(args.out_dir))
    t0 = time.time()
    gp = GRUBoxPredictor.from_checkpoint(args.gap_ckpt)
    npd = GRUBoxPredictor.from_checkpoint(args.noise_ckpt)
    checks = {"gap_ckpt_support": gp.support, "noise_ckpt_support": npd.support,
              "gap_support_covers_gaps_0_3": effective_policy(gp.support)["max_trailing_gap"] == 3,
              "noise_ckpt_full_history_only": npd.support["max_trailing_gap"] == 0 and npd.support["min_valid_obs"] == 10,
              "same_architecture": gp.meta["model_config"] == npd.meta["model_config"]}
    cfg, _, hold_dirs, split_sha = load_split_config(args.split_config, args.data_root)
    checks["split_matches_ckpts"] = gp.meta["train_info"]["split"]["sha256"] == npd.meta["train_info"]["split"]["sha256"] == split_sha
    sp = SamplingSpec.make("standard", 10)
    data, _ = load_sequences(hold_dirs)
    samples = enumerate_samples(data, sp)
    if args.max_windows:
        samples = samples[:args.max_windows]
    hb, hm, ht = build_raw_windows(data, samples, sp)
    seqs = np.array([s for s, _, _ in samples])
    seq_names = sorted(set(seqs.tolist()))
    N = len(samples)
    nh = gp.meta["train_info"]["augmentation"]["noisy_holdout"]
    ncfg = BoxNoiseConfig.from_dict(nh["config"])
    hbn = perturb_windows(hb, hm, ncfg, holdout_rng(nh["seed"]))
    if not args.max_windows:
        got = {str(g): hashlib.sha256(encode_raw(*apply_trailing_gaps(hbn, hm, np.full(N, g)), ht)[0].tobytes()).hexdigest()
               for g in GAPS}
        checks["noisy_inputs_identical_to_training_selection_holdout"] = got == nh["features_sha256_by_gap"]
    feats = history_features(hb)                                    # categories from CLEAN full history
    speed_lab, speed_q = tertile_labels(feats["speed"], ("slow", "medium", "fast"))
    turn_lab = np.where(~feats["moving"], "near_static", np.where(feats["turn_deg"] < TURN_BINS[0], "straight",
                        np.where(feats["turn_deg"] < TURN_BINS[1], "moderate", "sharp")))
    groupings = {"speed_hist": speed_lab, "turn_angle_hist": turn_lab}

    rng = np.random.default_rng(0)
    overall, macro, per_seq, paired, cat_rows, rows_seq, notes = {}, {}, {}, {}, [], [], {}
    for cond, base in (("clean", hb), ("noisy", hbn)):
        for g in GAPS:
            key = "{}_gap{}".format(cond, g)
            b, m = apply_trailing_gaps(base, hm, np.full(N, g))
            assert np.all(m.sum(1) == 10 - g)
            P = {"last_obs": b[:, 9 - g].copy(), "const_vel": const_vel(b, g)}
            tk = time.time()
            P["kalman"] = xyxy_to_cxcywh(np.array([kalman_gap_predict(h, mm) for h, mm in zip(cxcywh_to_xyxy(b), m)]))
            notes[key + "_kalman_seconds"] = time.time() - tk
            if g == 0:
                P["noise_gru"] = xyxy_to_cxcywh(npd.predict_xyxy(b, m))
            P["gap_gru"] = xyxy_to_cxcywh(gp.predict_xyxy(b, m))
            for k, v in P.items():
                assert np.all(np.isfinite(v)) and np.all(v[:, 2:] > 0), (key, k)
            M = {k: metrics(v, ht) for k, v in P.items()}
            overall[key] = {k: summarize(M[k]) for k in P}
            per_seq[key] = {s: {k: summarize(M[k], seqs == s) for k in P} for s in seq_names}
            macro[key] = {k: {kk: float(np.mean([per_seq[key][s][k][kk] for s in seq_names])) for kk in KEYS} for k in P}
            for s in seq_names:
                for k in P:
                    rows_seq.append(dict({"condition": cond, "gap": g, "horizon": g + 1, "sequence": s, "method": k},
                                         **per_seq[key][s][k]))
            paired[key] = {}
            for a, bb in (("gap_gru", "kalman"), ("gap_gru", "last_obs"), ("gap_gru", "const_vel"),
                          ("gap_gru", "noise_gru"), ("noise_gru", "kalman")):
                if a not in P or bb not in P:
                    continue
                d = {}
                for kk in ("iou_mean", "center_norm_mean", "rel_h_mean"):
                    v = np.array([per_seq[key][s][a][kk] - per_seq[key][s][bb][kk] for s in seq_names])
                    boots = v[rng.integers(0, len(v), size=(args.bootstrap, len(v)))].mean(1)
                    d[kk] = {"per_sequence": dict(zip(seq_names, v.tolist())), "macro": float(v.mean()),
                             "seq_bootstrap_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                             "first_better_in": int(((v > 0) if kk == "iou_mean" else (v < 0)).sum()),
                             "num_sequences": len(v)}
                d["window_iou_first_higher_frac"] = float((M[a]["iou"] > M[bb]["iou"]).mean())
                paired[key]["{}_minus_{}".format(a, bb)] = d
            for gname, lab in groupings.items():
                for c in sorted(set(lab)):
                    idx = lab == c
                    row = {"condition": cond, "gap": g, "grouping": gname, "category": c, "n": int(idx.sum())}
                    for k in P:
                        row[k + "_iou"] = float(M[k]["iou"][idx].mean())
                    row["gap_gru_minus_kalman_iou"] = row["gap_gru_iou"] - row["kalman_iou"]
                    per = [M["gap_gru"]["iou"][idx & (seqs == s)].mean() - M["kalman"]["iou"][idx & (seqs == s)].mean()
                           for s in seq_names if (idx & (seqs == s)).sum() >= 20]
                    row["gap_gru_beats_kalman_in_seqs"] = "{}/{}".format(int(sum(v > 0 for v in per)), len(per))
                    cat_rows.append(row)
            print(key, {k: round(v["iou_mean"], 4) for k, v in overall[key].items()}, flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"created": datetime.datetime.now().isoformat(timespec="seconds"),
               "command": " ".join([sys.executable, os.path.relpath(__file__, ROOT)] + (argv or sys.argv[1:])),
               "code": git_state(ROOT), "doc": __doc__, "checks": checks,
               "checkpoints": {n_: {"path": p.meta["path"], "sha256": p.meta["sha256"],
                                    "weights_epoch": p.meta["train_info"]["checkpoint"]["weights_epoch"],
                                    "training_git_commit": p.meta["train_info"]["git_commit"]}
                               for n_, p in (("gap_gru", gp), ("noise_gru", npd))},
               "split": {"path": args.split_config, "sha256": split_sha, "holdout_sequences": seq_names},
               "samples": {"source_windows": N, "per_sequence": {s: int((seqs == s).sum()) for s in seq_names}},
               "category_definitions": {"speed_hist": "tertiles {} of mean |dc|/h over the last 3 steps of the CLEAN "
                                                      "full history".format(speed_q),
                                        "turn_angle_hist": "angle c(t-4)-c(t-7) vs c(t-1)-c(t-4), clean full history"},
               "notes": notes, "overall_micro": overall, "overall_macro": macro, "per_sequence": per_seq,
               "paired_differences": paired, "per_category": cat_rows, "runtime_seconds": time.time() - t0}
    json.dump(summary, open(os.path.join(args.out_dir, "summary.json"), "w"), indent=2)
    with open(os.path.join(args.out_dir, "offline_by_gap.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "gap", "horizon", "method", "n"] + ["micro_" + k for k in KEYS] + ["macro_" + k for k in KEYS])
        for key, d in overall.items():
            cond, g = key.split("_gap")
            for k, r in d.items():
                w.writerow([cond, g, int(g) + 1, k, r["n"]] + [r[kk] for kk in KEYS] + [macro[key][k][kk] for kk in KEYS])
    with open(os.path.join(args.out_dir, "offline_per_sequence.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_seq[0].keys()))
        w.writeheader()
        w.writerows(rows_seq)
    with open(os.path.join(args.out_dir, "offline_per_category.csv"), "w", newline="") as f:
        fields = sorted({k for r in cat_rows for k in r}, key=lambda k: (k not in ("condition", "gap", "grouping", "category", "n"), k))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(cat_rows)
    print(json.dumps(checks, indent=1))
    print("done in {:.0f}s -> {}".format(time.time() - t0, args.out_dir))


if __name__ == "__main__":
    main()
