#!/bin/bash
# Seed replication on the Mac (CPU): train each GRU variant with several seeds, then track DanceTrack val
# (cached detections, OC-SORT defaults) and score it with the same TrackEval script as every earlier run.
#   bash gru_runs/seeds_mac/run_seeds.sh "noise standard" "0 1 2 3 4"
set -uo pipefail
cd ~/oc-sort-gru
PY="$HOME/anaconda3/envs/ocsort/bin/python -u"
VARIANTS=${1:-"noise standard"}
SEEDS=${2:-"0 1 2 3 4"}
ROOT=gru_runs/seeds_mac
for seed in $SEEDS; do
  for v in $VARIANTS; do
    OUT=$ROOT/$v/seed$seed
    EXPN=seed_${v}_s${seed}
    case $v in
      noise)    EXTRA="--box_noise jitter_v1"; TAG="noise-augmented v1 (jitter_v1), standard mode, split v2, seed $seed, Mac CPU" ;;
      standard) EXTRA="";                      TAG="standard v1, split v2, seed $seed, Mac CPU" ;;
    esac
    echo "=== $(date '+%H:%M:%S') train $v seed $seed"
    if [ ! -e $OUT/last.pt ]; then
      mkdir -p $OUT
      $PY -m gru_motion.train --split_config configs/gru/dancetrack_split_v2.json \
        --training_mode standard $EXTRA --history_len 10 --hidden_size 64 --num_layers 1 \
        --epochs 30 --batch_size 512 --lr 1e-3 --smooth_l1_beta 1.0 --seed $seed --device cpu \
        --out_dir $OUT --overwrite --tag "$TAG" > $OUT/train.log 2>&1 || { echo "train failed: $OUT"; continue; }
    fi
    echo "=== $(date '+%H:%M:%S') track $v seed $seed"
    if [ ! -e $OUT/trackeval/pedestrian_summary.txt ]; then
      $PY tools/run_ocsort_dance_local.py -f exps/example/mot/yolox_dancetrack_val.py \
        -c pretrained/ocsort_dance_model.pth.tar --fuse --track_only --expn $EXPN \
        --tracker ocsort_gru --gru_ckpt $OUT/best.pt > $OUT/track.log 2>&1 || { echo "track failed: $OUT"; continue; }
      $PY baseline_results/scripts/run_trackeval.py --results YOLOX_outputs/$EXPN/${EXPN}_val \
        --out $OUT/trackeval > $OUT/trackeval.log 2>&1 || { echo "trackeval failed: $OUT"; continue; }
    fi
    grep -A1 "^HOTA" $OUT/trackeval/pedestrian_summary.txt | tail -1 | cut -c1-80
  done
done
echo "=== $(date '+%H:%M:%S') all done"
