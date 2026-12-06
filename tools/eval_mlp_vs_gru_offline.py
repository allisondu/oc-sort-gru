"""Offline next-box accuracy of GRU vs MLP checkpoints on the split-v2 holdout (5 DanceTrack train sequences),
standard windows (full 10-frame history), clean and fixed-noisy histories (the noisy holdout the noise-augmented
training runs used, regenerated from a checkpoint's recorded config and hash-checked). Targets are always the
clean ground-truth box.

    python tools/eval_mlp_vs_gru_offline.py --out gru_runs/evaluations/mlp_vs_gru/offline.json \
        --ckpt gru_noise=gru_runs/seeds_mac/noise/seed0/best.pt mlp_noise=gru_runs/seeds_mac/mlp_noise/seed0/best.pt ...
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gru_motion.augment import BoxNoiseConfig, holdout_rng, perturb_windows          # noqa: E402
from gru_motion.data import (SamplingSpec, build_raw_windows, encode_raw, enumerate_samples,  # noqa: E402
                             load_sequences, load_split_config)
from gru_motion.eval_offline import iou_xyxy                                          # noqa: E402
from gru_motion.features import cxcywh_to_xyxy                                       # noqa: E402
from gru_motion.predictor import GRUBoxPredictor                                     # noqa: E402

L = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--noise_ref", default="gru_runs/seeds_mac/noise/seed0/best.pt",
                    help="checkpoint whose recorded noisy holdout defines the noisy condition")
    ap.add_argument("--split_config", default="configs/gru/dancetrack_split_v2.json")
    ap.add_argument("--data_root", default="datasets_gru/dancetrack_gt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    _, _, hold_dirs, _ = load_split_config(a.split_config, a.data_root)
    spec = SamplingSpec.make("standard", L)
    data, _ = load_sequences(hold_dirs)
    samples = enumerate_samples(data, spec)
    hb, hm, ht = build_raw_windows(data, samples, spec)
    assert hm.all()
    seqs = np.array([s for s, _, _ in samples])

    ref = GRUBoxPredictor.from_checkpoint(a.noise_ref).meta
    nh = ref["training_conditions"]["augmentation"]["noisy_holdout"]
    hist_noisy = perturb_windows(hb, hm, BoxNoiseConfig.from_dict(nh["config"]), holdout_rng(nh["seed"]))
    nf, _, _ = encode_raw(hist_noisy, hm, ht)
    noisy_ok = hashlib.sha256(nf.tobytes()).hexdigest() == nh["features_sha256"]
    gt = cxcywh_to_xyxy(ht)

    out = {"num_windows": len(samples), "noisy_holdout_hash_matches_training": bool(noisy_ok), "models": {}}
    for item in a.ckpt:
        name, path = item.split("=", 1)
        p = GRUBoxPredictor.from_checkpoint(path)
        r = {"arch": p.meta["model_config"].get("arch", "gru"), "num_params": p.meta["num_params"], "path": path}
        for cond, hist in (("clean", hb), ("noisy", hist_noisy)):
            t0 = time.perf_counter()
            pred = np.concatenate([p.predict_xyxy(hist[i:i + 4096], hm[i:i + 4096]) for i in range(0, len(hist), 4096)])
            dt = time.perf_counter() - t0
            iou = iou_xyxy(pred, gt)
            r[cond] = {"iou_mean": float(iou.mean()), "iou_ge_0.7": float((iou >= 0.7).mean()),
                       "macro_iou": float(np.mean([iou[seqs == s].mean() for s in sorted(set(seqs))])),
                       "us_per_window_batched": dt / len(hist) * 1e6}
        out["models"][name] = r
        print(f"{name:22s} {r['arch']:4s} params {r['num_params']:6d} | clean IoU {r['clean']['iou_mean']:.4f} "
              f"| noisy IoU {r['noisy']['iou_mean']:.4f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("noisy holdout hash matches training:", noisy_ok)


if __name__ == "__main__":
    main()
