#!/bin/bash
# Waits for each partial-history GRU checkpoint trained on Great Lakes (gru_runs/seeds_gl/partial/seed*),
# copies it to gru_runs/seeds_mac/partial/seed*, then tracks DanceTrack val and scores it with TrackEval.
set -uo pipefail
cd ~/oc-sort-gru
PY="$HOME/anaconda3/envs/ocsort/bin/python -u"
ROOT=gru_runs/seeds_mac/partial
for seed in ${1:-0 1 2 3 4}; do
  OUT=$ROOT/seed$seed
  EXPN=seed_partial_s${seed}
  until [ -e $OUT/last.pt ]; do
    if ssh -o BatchMode=yes greatlakes "test -e oc-sort-gru/gru_runs/seeds_gl/partial/seed$seed/last.pt" 2>/dev/null; then
      mkdir -p $ROOT && rsync -aq greatlakes:oc-sort-gru/gru_runs/seeds_gl/partial/seed$seed/ $OUT.tmp/ && mv $OUT.tmp $OUT
      echo "=== $(date '+%H:%M:%S') copied partial seed $seed: $(tail -1 $OUT/train.log)"
    else
      sleep 30
    fi
  done
  if [ ! -e $OUT/trackeval/pedestrian_summary.txt ]; then
    echo "=== $(date '+%H:%M:%S') track partial seed $seed"
    $PY tools/run_ocsort_dance_local.py -f exps/example/mot/yolox_dancetrack_val.py \
      -c pretrained/ocsort_dance_model.pth.tar --fuse --track_only --expn $EXPN \
      --tracker ocsort_gru --gru_ckpt $OUT/best.pt > $OUT/track.log 2>&1 || { echo "track failed: $OUT"; continue; }
    $PY baseline_results/scripts/run_trackeval.py --results YOLOX_outputs/$EXPN/${EXPN}_val \
      --out $OUT/trackeval > $OUT/trackeval.log 2>&1 || { echo "trackeval failed: $OUT"; continue; }
  fi
  echo "partial seed $seed: $(sed -n 2p $OUT/trackeval/pedestrian_summary.txt | cut -c1-80)"
done
echo "=== $(date '+%H:%M:%S') partial all done"
