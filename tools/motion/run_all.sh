#!/usr/bin/env bash
# Person B experiment grid: 4 training configs x {MLP, GRU} x 3 seeds = 24 runs,
# then evaluation and the KF diagnosis. Run from the repo root.
#   bash tools/motion/run_all.sh            # full grid
#   SEEDS="0" bash tools/motion/run_all.sh  # quick single-seed pass
set -euo pipefail
GT=${GT:-dancetrack_gt}
CK=${CK:-ckpts/motion}
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-10}

[ -d "$GT/val" ] || python tools/motion/download_dancetrack_gt.py --out "$GT"

OCC="--occ-p 0.5 --max-gap 30 --drop-p 0.1 --trunc-p 0.2"
declare -A CFG=(
  [clean]=""                          # replicates the original standalone test
  [occ]="$OCC"                        # occlusion-aware training
  [occnoise]="$OCC --noise 0.03"      # + detector-like jitter  (use this one in OC-SORT)
  [center]="$OCC --noise 0.03 --mode center"   # center-only ablation
)

for name in clean occ occnoise center; do
  for arch in mlp gru; do
    for s in $SEEDS; do
      out="$CK/${arch}_${name}_s${s}.pt"
      [ -f "$out" ] && { echo "skip $out"; continue; }
      python tools/motion/train_motion.py --gt-root "$GT" --arch "$arch" --seed "$s" \
        --epochs "$EPOCHS" ${CFG[$name]} --out "$out"
    done
  done
done

python tools/motion/eval_motion.py --gt-root "$GT" --ckpts "$CK/*.pt" --out results/motion
python tools/motion/diagnose_kf.py --gt-root "$GT" --out results/motion/kf_diag.csv
