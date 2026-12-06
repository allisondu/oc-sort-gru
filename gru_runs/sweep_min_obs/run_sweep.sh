#!/bin/bash
# Eligibility sweep: track DanceTrack val with each partial-history GRU seed, requiring at least K real
# observations in the 10-frame window before the GRU replaces the Kalman box (K=3 is the trained default).
#   bash gru_runs/sweep_min_obs/run_sweep.sh "5 7 10" "0 1 2 3 4"
set -uo pipefail
cd ~/oc-sort-gru
PY="$HOME/anaconda3/envs/ocsort/bin/python -u"
for k in ${1:-5 7 10}; do
  for seed in ${2:-0 1 2 3 4}; do
    OUT=gru_runs/sweep_min_obs/k$k/seed$seed; EXPN=sweep_partial_k${k}_s${seed}
    [ -e $OUT/trackeval/pedestrian_summary.txt ] && continue
    mkdir -p $OUT
    $PY tools/run_ocsort_dance_local.py -f exps/example/mot/yolox_dancetrack_val.py \
      -c pretrained/ocsort_dance_model.pth.tar --fuse --track_only --expn $EXPN --tracker ocsort_gru \
      --gru_ckpt gru_runs/seeds_mac/partial/seed$seed/best.pt --gru_min_obs $k > $OUT/track.log 2>&1 \
      || { echo "track failed k$k s$seed"; continue; }
    $PY baseline_results/scripts/run_trackeval.py --results YOLOX_outputs/$EXPN/${EXPN}_val --out $OUT/trackeval \
      > $OUT/trackeval.log 2>&1 || { echo "trackeval failed k$k s$seed"; continue; }
    echo "k$k seed$seed $(sed -n 2p $OUT/trackeval/pedestrian_summary.txt | awk '{print "HOTA",$1,"IDSW",$24}')"
  done
done
echo "sweep done $(date +%T)"
