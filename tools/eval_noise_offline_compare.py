"""
Offline comparison: standard (clean-trained) GRU vs noise-augmented GRU vs
non-learned baselines, on the five TRAIN-split holdout sequences of split v2
(never the official validation split). EVALUATION ONLY - nothing is tuned.

    python tools/eval_noise_offline_compare.py \
        --std_ckpt gru_runs/standard_v1/seed0_a40/best.pt \
        --noise_ckpt gru_runs/noise_augmented/standard_v1_seed0_a40/best.pt \
        --out_dir gru_runs/evaluations/noise_augmented_v1_comparison/offline

Samples: every standard (fully observed 10-frame) window of the holdout
sequences, identical to gru_motion.eval_offline / training (same order).

History conditions (targets are ALWAYS the clean GT box at t; every method of a
condition receives exactly the same history boxes):
  clean            GT histories.
  noisy_fixed      the noise-augmented run's fixed noisy-holdout realisation,
                   regenerated from the noise checkpoint's recorded config and
                   seed and verified against its recorded features_sha256
                   (independent noise per window slot, so overlapping windows
                   see different noise on the same frame).
  noisy_per_frame  DIAGNOSTIC: same noise distribution, but every GT box is
                   perturbed ONCE (stream default_rng([seed, 3])) and shared
                   by all windows containing it - like a detection. Allows the
                   whole-track Kalman (kalman_track) to run on noisy input too.

Methods: last_obs, const_vel, kalman_win (OC-SORT KalmanBoxTracker on the 10
window boxes), kalman_track (diagnostic; whole track, not defined for
noisy_fixed), gru_std, gru_noise. Kalman/CV always use the same (noisy)
observations as the GRUs.

History-derived categories (speed, turn angle, CV error) are computed from the
CLEAN history so a window keeps its category across conditions; crowding is
the number of GT objects in frame t-1.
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
from gru_motion.augment import BoxNoiseConfig, holdout_rng, perturb_windows          # noqa: E402
from gru_motion.data import (SamplingSpec, build_raw_windows, encode_raw, enumerate_samples,  # noqa: E402
                             load_sequences, load_split_config)
from gru_motion.eval_offline import (TURN_BINS, git_state, history_features, iou_xyxy,  # noqa: E402
                                     kalman_track_predictions, kalman_window_predict, pred_const_vel,
                                     pred_last_obs, summarize, tertile_labels, window_metrics)
from gru_motion.features import build_window, cxcywh_to_xyxy, xyxy_to_cxcywh            # noqa: E402
from gru_motion.predictor import GRUBoxPredictor                                       # noqa: E402

L = 10
CONDITIONS = ("clean", "noisy_fixed", "noisy_per_frame")
METHODS = ("last_obs", "const_vel", "kalman_win", "kalman_track", "gru_std", "gru_noise")
PAIRS = (("gru_noise", "gru_std"), ("gru_noise", "kalman_win"), ("gru_std", "kalman_win"),
         ("gru_noise", "const_vel"), ("gru_std", "const_vel"), ("gru_noise", "last_obs"), ("gru_std", "last_obs"))
KEYS = ("iou_mean", "iou_median", "iou_ge_0.5", "iou_ge_0.7", "center_norm_mean", "center_norm_median",
        "rel_w_mean", "rel_h_mean", "assoc_prefers_other_object")


def per_frame_noisy_data(data, cfg, seed):
    """Perturb every GT box once (sorted (seq, id, frame) order). Returns new {seq: {id: {frame: xyxy}}}."""
    keys = [(s, i, f) for s in sorted(data) for i in sorted(data[s]) for f in sorted(data[s][i])]
    boxes = xyxy_to_cxcywh(np.array([data[s][i][f] for s, i, f in keys]))[:, None, :]   # (N, 1, 4)
    noisy = perturb_windows(boxes, np.ones((len(keys), 1)), cfg, np.random.default_rng([int(seed), 3]))[:, 0]
    nx = cxcywh_to_xyxy(noisy)
    out = {s: {i: {} for i in data[s]} for s in data}
    for (s, i, f), b in zip(keys, nx):
        out[s][i][f] = b
    return out


def predict_all(hist, mask, preds_gru, track_data, samples):
    p, notes = {}, {}
    p["last_obs"] = pred_last_obs(hist)
    p["const_vel"], notes["const_vel_size_clipped"] = pred_const_vel(hist)
    t0 = time.time()
    p["kalman_win"] = xyxy_to_cxcywh(np.array([kalman_window_predict(h) for h in cxcywh_to_xyxy(hist)]))
    notes["kalman_win_seconds"] = time.time() - t0
    if track_data is not None:
        tp = {(s, i): kalman_track_predictions(track_data[s][i]) for s, i in sorted({(s, i) for s, i, _ in samples})}
        p["kalman_track"] = xyxy_to_cxcywh(np.array([tp[(s, i)][t] for s, i, t in samples]))
    for name, pr in preds_gru.items():
        p[name] = xyxy_to_cxcywh(pr.predict_xyxy(hist, mask))
    for m, v in p.items():
        assert np.all(np.isfinite(v)) and np.all(v[:, 2:] > 0), "invalid boxes from " + m
    return p, notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--std_ckpt", required=True)
    ap.add_argument("--noise_ckpt", required=True)
    ap.add_argument("--split_config", default="configs/gru/dancetrack_split_v2.json")
    ap.add_argument("--data_root", default="datasets_gru/dancetrack_gt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--reference_eval", default="gru_runs/evaluations/standard_v1_holdout/summary.json",
                    help="previous offline evaluation; clean results must reproduce it")
    args = ap.parse_args(argv)
    if os.path.exists(os.path.join(args.out_dir, "offline_summary.json")):
        sys.exit("{} already holds results".format(args.out_dir))
    t_start = time.time()
    checks = {}

    # ---- models ----------------------------------------------------------------
    gru = {"gru_std": GRUBoxPredictor.from_checkpoint(args.std_ckpt), "gru_noise": GRUBoxPredictor.from_checkpoint(args.noise_ckpt)}
    ms, mn = gru["gru_std"].meta, gru["gru_noise"].meta
    checks["same_architecture"] = ms["model_config"] == mn["model_config"] and ms["num_params"] == mn["num_params"]
    checks["same_feature_version_and_history"] = (ms["feature_version"], ms["history_len"]) == (mn["feature_version"], mn["history_len"]) == (1, L)
    checks["same_inference_support"] = ms["inference_support"] == mn["inference_support"]
    checks["same_normalization"] = ms["train_info"]["normalization"]["in_mean"] == mn["train_info"]["normalization"]["in_mean"] \
        and ms["train_info"]["normalization"]["out_std"] == mn["train_info"]["normalization"]["out_std"]
    checks["std_trained_clean"] = ms["training_conditions"]["augmentation"] is None
    aug = mn["training_conditions"]["augmentation"]
    checks["noise_ckpt_has_augmentation"] = aug is not None

    # ---- samples (holdout of the split; never val) -----------------------------
    cfg, _, hold_dirs, split_sha = load_split_config(args.split_config, args.data_root)
    checks["split_matches_both_ckpts"] = ms["train_info"]["split"]["sha256"] == mn["train_info"]["split"]["sha256"] == split_sha
    spec = SamplingSpec.make("standard", L)
    data, _ = load_sequences(hold_dirs)
    samples = enumerate_samples(data, spec)
    N = len(samples)
    hb, hm, ht = build_raw_windows(data, samples, spec)
    assert hm.all()
    gt = ht.copy()
    seqs = np.array([s for s, _, _ in samples])
    seq_names = sorted(set(seqs.tolist()))
    checks["num_windows_matches_training_holdout"] = N == mn["train_info"]["num_holdout_windows"] == ms["train_info"]["num_holdout_windows"]

    # ---- conditions ------------------------------------------------------------
    nh = aug["noisy_holdout"]
    ncfg = BoxNoiseConfig.from_dict(nh["config"])
    hist_fixed = perturb_windows(hb, hm, ncfg, holdout_rng(nh["seed"]))
    nf, _, _ = encode_raw(hist_fixed, hm, ht)
    checks["noisy_fixed_identical_to_training_noisy_holdout"] = hashlib.sha256(nf.tobytes()).hexdigest() == nh["features_sha256"]
    noisy_data = per_frame_noisy_data(data, ncfg, nh["seed"])
    hist_pf = np.zeros_like(hb)
    for j, (s, i, t) in enumerate(samples):
        hist_pf[j], m = build_window(noisy_data[s][i], t, L)
        assert m.all()
    conds = {"clean": (hb, data), "noisy_fixed": (hist_fixed, None), "noisy_per_frame": (hist_pf, noisy_data)}
    cond_hash = {c: hashlib.sha256(np.ascontiguousarray(h).tobytes()).hexdigest() for c, (h, _) in conds.items()}
    checks["targets_clean_and_identical"] = True     # `gt` is used for every condition and method

    # ---- other GT objects at t (association proxy) ----------------------------
    by_frame = {}
    for s in data:
        for tid, fr in data[s].items():
            for f, b in fr.items():
                by_frame.setdefault((s, f), []).append((tid, b))
    others = [np.array([b for i, b in by_frame[(s, t)] if i != tid]) for s, tid, t in samples]

    # ---- categories from CLEAN history ----------------------------------------
    feats = history_features(hb)
    turn_lab = np.where(~feats["moving"], "near_static", np.where(feats["turn_deg"] < TURN_BINS[0], "straight",
                        np.where(feats["turn_deg"] < TURN_BINS[1], "moderate", "sharp")))
    speed_lab, speed_q = tertile_labels(feats["speed"], ("slow", "medium", "fast"))
    cvh_lab, cvh_q = tertile_labels(feats["cv_err_hist"])
    crowd = np.array([len(by_frame.get((s, t - 1), [])) for s, _, t in samples])
    crowd_lab = np.where(crowd <= 5, "<=5", np.where(crowd <= 10, "6-10", ">10"))
    groupings = {"speed_hist": speed_lab, "turn_angle_hist": turn_lab, "cv_error_hist": cvh_lab, "crowding_t-1": crowd_lab}

    rng = np.random.default_rng(0)
    results, per_seq, macro, paired, cat_rows, notes = {}, {}, {}, {}, [], {}
    for c, (hist, track_data) in conds.items():
        preds, notes[c] = predict_all(hist, hm, gru, track_data, samples)
        M = {}
        for m, p in preds.items():
            M[m] = window_metrics(p, gt)
            px, own = cxcywh_to_xyxy(p), M[m]["iou"]
            M[m]["prefers_other"] = np.array([o.size > 0 and iou_xyxy(px[j][None], o).max() > own[j]
                                              for j, o in enumerate(others)])
        meths = [m for m in METHODS if m in preds]
        results[c] = {m: summarize(M[m]) for m in meths}
        per_seq[c] = {s: {m: summarize(M[m], seqs == s) for m in meths} for s in seq_names}
        macro[c] = {m: {k: float(np.mean([per_seq[c][s][m][k] for s in seq_names])) for k in KEYS} for m in meths}
        paired[c] = {}
        for a, b in PAIRS:
            d = {}
            for k in ("iou_mean", "center_norm_mean", "rel_w_mean", "rel_h_mean", "assoc_prefers_other_object"):
                v = np.array([per_seq[c][s][a][k] - per_seq[c][s][b][k] for s in seq_names])
                boots = v[rng.integers(0, len(v), size=(args.bootstrap, len(v)))].mean(1)
                d[k] = {"per_sequence": dict(zip(seq_names, v.tolist())), "macro": float(v.mean()),
                        "seq_bootstrap_95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                        "first_better_in": int(((v > 0) if k == "iou_mean" else (v < 0)).sum()), "num_sequences": len(v)}
            # window-level win rate (descriptive; windows are not independent)
            d["window_iou_first_higher_frac"] = float((M[a]["iou"] > M[b]["iou"]).mean())
            paired[c]["{}_minus_{}".format(a, b)] = d
        for g, lab in groupings.items():
            for cat in sorted(set(lab)):
                idx = lab == cat
                row = {"condition": c, "grouping": g, "category": cat, "n": int(idx.sum()),
                       "n_sequences": int(len(set(seqs[idx])))}
                for m in meths:
                    row[m + "_iou"] = float(M[m]["iou"][idx].mean())
                    row[m + "_center_norm"] = float(M[m]["center_norm"][idx].mean())
                row["noise_minus_std_iou"] = row["gru_noise_iou"] - row["gru_std_iou"]
                row["noise_minus_std_center_norm"] = row["gru_noise_center_norm"] - row["gru_std_center_norm"]
                row["noise_minus_kalman_win_iou"] = row["gru_noise_iou"] - row["kalman_win_iou"]
                row["std_minus_kalman_win_iou"] = row["gru_std_iou"] - row["kalman_win_iou"]
                per = [M["gru_noise"]["iou"][idx & (seqs == s)].mean() - M["gru_std"]["iou"][idx & (seqs == s)].mean()
                       for s in seq_names if (idx & (seqs == s)).sum() >= 20]
                row["noise_beats_std_iou_in_seqs"] = "{}/{}".format(int(sum(v > 0 for v in per)), len(per))
                cat_rows.append(row)

    # ---- reproduction of the previous single-model evaluation (clean) ----------
    if os.path.isfile(args.reference_eval):
        ref = json.load(open(args.reference_eval))["overall_micro"]
        pairs = {"last_obs": "last_obs", "const_vel": "const_vel", "kalman_win": "kalman_win",
                 "kalman_track": "kalman_track", "gru_std": "gru"}
        checks["clean_reproduces_previous_offline_eval"] = all(
            abs(results["clean"][a]["iou_mean"] - ref[b]["iou_mean"]) < 1e-12 and
            abs(results["clean"][a]["center_norm_mean"] - ref[b]["center_norm_mean"]) < 1e-12 for a, b in pairs.items())

    # ---- write -----------------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable, os.path.relpath(__file__, ROOT)] + (argv or sys.argv[1:])),
        "code": git_state(ROOT), "doc": __doc__, "checks": checks,
        "checkpoints": {k: {"path": v.meta["path"], "sha256": v.meta["sha256"],
                            "weights_epoch": v.meta["train_info"]["checkpoint"]["weights_epoch"],
                            "training_git_commit": v.meta["train_info"]["git_commit"],
                            "inference_support": v.support,
                            "augmentation": v.meta["training_conditions"]["augmentation"]} for k, v in gru.items()},
        "split": {"path": args.split_config, "sha256": split_sha, "holdout_sequences": seq_names},
        "samples": {"total": N, "per_sequence": {s: int((seqs == s).sum()) for s in seq_names}},
        "conditions": {"noise_config": ncfg.to_dict(), "noisy_fixed_seed": nh["seed"],
                       "noisy_fixed_features_sha256": nh["features_sha256"], "noisy_per_frame_stream": [nh["seed"], 3],
                       "history_sha256": cond_hash},
        "category_definitions": {"speed_hist": "tertiles {} of mean |dc|/h over last 3 steps (clean history)".format(speed_q),
                                 "cv_error_hist": "tertiles {} of mean CV residual / h over the window (clean)".format(cvh_q),
                                 "turn_angle_hist": "angle between c(t-4)-c(t-7) and c(t-1)-c(t-4), bins {} deg".format(TURN_BINS),
                                 "crowding_t-1": "number of GT objects in frame t-1"},
        "notes": notes, "overall_micro": results, "overall_macro": macro, "per_sequence": per_seq,
        "paired_differences": paired, "per_category": cat_rows, "runtime_seconds": time.time() - t_start,
    }
    json.dump(summary, open(os.path.join(args.out_dir, "offline_summary.json"), "w"), indent=2)
    with open(os.path.join(args.out_dir, "offline_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "method", "n"] + ["micro_" + k for k in KEYS] + ["macro_" + k for k in KEYS])
        for c in results:
            for m in results[c]:
                w.writerow([c, m, results[c][m]["n"]] + [results[c][m][k] for k in KEYS] + [macro[c][m][k] for k in KEYS])
    with open(os.path.join(args.out_dir, "offline_per_sequence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "sequence", "method", "n"] + list(KEYS))
        for c in per_seq:
            for s in seq_names:
                for m, r in per_seq[c][s].items():
                    w.writerow([c, s, m, r["n"]] + [r[k] for k in KEYS])
    with open(os.path.join(args.out_dir, "offline_per_category.csv"), "w", newline="") as f:
        fields = sorted({k for r in cat_rows for k in r}, key=lambda k: (k not in ("condition", "grouping", "category", "n", "n_sequences"), k))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(cat_rows)
    print(json.dumps(checks, indent=1))
    for c in results:
        print(c, {m: round(r["iou_mean"], 4) for m, r in results[c].items()})
    print("done in {:.0f}s".format(time.time() - t_start))
    return summary


if __name__ == "__main__":
    main()
