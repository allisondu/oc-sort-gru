#!/bin/bash
# Wait for Great Lakes checkpoints gru_runs/seeds_gl/<variant>/seed<N>, copy them to gru_runs/seeds_mac/<variant>/,
# then track DanceTrack val (cached detections) and score with TrackEval.
#   bash gru_runs/seeds_mac/track_from_gl.sh <variant> "<seeds>" [min_obs]
#   min_obs (optional) -> --gru_min_obs K, results under gru_runs/seeds_mac/<variant>_k<K>/
set -uo pipefail
cd ~/oc-sort-gru
PY="$HOME/anaconda3/envs/ocsort/bin/python -u"
V=$1; SEEDS=${2:-"0 1 2 3 4"}; K=${3:-}
for seed in $SEEDS; do
  CK=gru_runs/seeds_mac/$V/seed$seed
  until [ -e $CK/last.pt ]; do
    if ssh -o BatchMode=yes greatlakes "test -e oc-sort-gru/gru_runs/seeds_gl/$V/seed$seed/last.pt" 2>/dev/null; then
      mkdir -p gru_runs/seeds_mac/$V && rsync -aq greatlakes:oc-sort-gru/gru_runs/seeds_gl/$V/seed$seed/ $CK.tmp$$/ \
        && { [ -e $CK/last.pt ] && rm -rf "${CK:?}.tmp$$" || mv $CK.tmp$$ $CK; }
      echo "=== $(date +%T) copied $V seed $seed"
    else
      sleep 30
    fi
  done
  if [ -n "$K" ]; then OUT=gru_runs/seeds_mac/${V}_k$K/seed$seed; EXPN=seed_${V}_k${K}_s$seed; EXTRA="--gru_min_obs $K"
  else OUT=$CK; EXPN=seed_${V}_s$seed; EXTRA=""; fi
  mkdir -p $OUT
  if [ ! -e $OUT/trackeval/pedestrian_summary.txt ]; then
    $PY tools/run_ocsort_dance_local.py -f exps/example/mot/yolox_dancetrack_val.py \
      -c pretrained/ocsort_dance_model.pth.tar --fuse --track_only --expn $EXPN --tracker ocsort_gru \
      --gru_ckpt $CK/best.pt $EXTRA > $OUT/track.log 2>&1 || { echo "track failed $EXPN"; continue; }
    $PY baseline_results/scripts/run_trackeval.py --results YOLOX_outputs/$EXPN/${EXPN}_val --out $OUT/trackeval \
      > $OUT/trackeval.log 2>&1 || { echo "trackeval failed $EXPN"; continue; }
  fi
  echo "$EXPN $(sed -n 2p $OUT/trackeval/pedestrian_summary.txt | awk '{print "HOTA",$1,"IDF1",$30,"IDSW",$24}')"
done
echo "=== $(date +%T) $V ${K:+k$K }done"
