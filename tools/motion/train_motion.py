"""Train an MLP or GRU motion predictor on DanceTrack GT tracks.

Examples
  # replicate the original standalone setup (clean, one-step, full history)
  python tools/motion/train_motion.py --arch gru --seed 0 --out ckpts/gru_clean_s0.pt

  # occlusion-aware + detector-noise training (the one to use inside OC-SORT)
  python tools/motion/train_motion.py --arch gru --occ-p 0.5 --drop-p 0.1 --trunc-p 0.2 \
      --noise 0.03 --seed 0 --out ckpts/gru_occnoise_s0.pt

  # center-only ablation
  python tools/motion/train_motion.py --arch mlp --mode center --occ-p 0.5 --noise 0.03 ...

Each epoch draws fresh samples (new gaps / dropouts / noise), so augmentation varies.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from motion_models import data, nets  # noqa: E402
from motion_models.predictor import MotionPredictor  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--gt-root", default="dancetrack_gt", help="folder with train/ and val/ gt txts")
    p.add_argument("--arch", choices=["mlp", "gru"], required=True)
    p.add_argument("--mode", choices=["box", "center"], default="box",
                   help="center: predict only (cx, cy); w, h carried from last observation")
    p.add_argument("--K", type=int, default=10)
    p.add_argument("--hidden", type=int, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--stride", type=int, default=2, help="subsample training targets per epoch")
    p.add_argument("--seed", type=int, default=0)
    # augmentation
    p.add_argument("--occ-p", type=float, default=0.0, help="fraction of samples with a gap > 1")
    p.add_argument("--max-gap", type=int, default=30, help="longest simulated occlusion (frames)")
    p.add_argument("--drop-p", type=float, default=0.0, help="per-frame dropout inside the history")
    p.add_argument("--trunc-p", type=float, default=0.0, help="fraction of 'young' tracks (<K obs)")
    p.add_argument("--min-obs", type=int, default=2)
    p.add_argument("--noise", type=float, default=0.0, help="history box jitter, fraction of w/h")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def draw(bank, rng, a, train=True):
    tg = bank.targets_with_history(1)
    tg = rng.permutation(tg)[: len(tg) // a.stride]
    gaps = data.train_gaps(len(tg), rng, a.occ_p, a.max_gap)
    return data.sample_histories(bank, tg, gaps, a.K, rng, drop_p=a.drop_p, trunc_p=a.trunc_p,
                                 min_obs=a.min_obs, noise=a.noise,
                                 lookback=3 * a.K if (a.drop_p > 0) else None)


def main():
    a = parse()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    root = Path(a.gt_root)
    train_bank = data.TrackBank(data.load_tracks(root / "train"))
    val_bank = data.TrackBank(data.load_tracks(root / "val"))
    print(f"train frames {len(train_bank):,} | val frames {len(val_bank):,} | device {a.device}")

    # normalization from one augmented draw (over valid slots only; 'valid' channel left raw)
    h, d, v, t, g = draw(train_bank, rng, a)
    X = data.encode_hist(h, d, v, a.mode); Y = data.encode_target(h, t, g, a.mode)
    mu_x, sd_x = X[v].mean(0), X[v].std(0) + 1e-8
    mu_x[-1], sd_x[-1] = 0.0, 1.0
    stats = {"mu_x": mu_x, "sd_x": sd_x, "mu_y": Y.mean(0), "sd_y": Y.std(0) + 1e-8}

    cfg = {k: getattr(a, k.replace("-", "_")) for k in
           ["arch", "mode", "K", "hidden", "seed", "occ_p", "max_gap", "drop_p", "trunc_p",
            "min_obs", "noise", "epochs"]}
    model = nets.build(a.arch, a.K, data.n_features(a.mode), data.n_outputs(a.mode), a.hidden)
    pred = MotionPredictor(model, cfg, stats, a.device)
    print(f"{a.arch} ({a.mode}) params: {sum(p.numel() for p in model.parameters()):,}")

    # fixed clean one-step val set for monitoring
    vt = val_bank.targets_with_history(a.K, stride=5)
    vh, vd, vv, vtg, _ = data.sample_histories(val_bank, vt, 1, a.K)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    loss_fn = nn.SmoothL1Loss()
    for ep in range(a.epochs):
        t0 = time.time()
        if ep > 0:
            h, d, v, t, g = draw(train_bank, rng, a)
        Xt = torch.tensor(pred.encode_x(h, d, v), dtype=torch.float32)
        Yt = torch.tensor((data.encode_target(h, t, g, a.mode) - stats["mu_y"]) / stats["sd_y"],
                          dtype=torch.float32)
        model.train(); perm = torch.randperm(len(Xt)); total = 0.0
        for i in range(0, len(Xt), a.batch):
            idx = perm[i:i + a.batch]
            xb, yb = Xt[idx].to(a.device), Yt[idx].to(a.device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        sched.step(); model.eval()
        viou = data.iou_cxcywh(pred.predict(vh, vd, vv), vtg).mean()
        print(f"epoch {ep + 1}/{a.epochs}  loss {total / len(Xt):.4f}  "
              f"val one-step IoU {viou:.4f}  ({time.time() - t0:.0f}s)")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pred.save(a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(cfg, indent=2))
    print("saved", a.out)


if __name__ == "__main__":
    main()
