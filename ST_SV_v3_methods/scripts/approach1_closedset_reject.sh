#!/usr/bin/env bash
# APPROACH 1 — closed-set classification + rejection (AASIST / WIN)
#   Train: softmax CE over the 24 known generators (the same run as approach 3).
#   Test:  argmax over the known generators; a clip is rejected as UNSEEN when the detector score
#          passes the threshold fixed on dev. Every detector (knn, nsd, msp, maxlogit, energy) is reported.
#
#   bash scripts/approach1_closedset_reject.sh aasist          # seed 688
#   bash scripts/approach1_closedset_reject.sh win 1           # WIN, seed 1
#   bash scripts/approach1_closedset_reject.sh both            # both backbones
#   SMOKE=1 / DRY=1 / FORCE=1 : see scripts/_common.sh
# Result: exp/<model>_ce[_s<seed>]_sel-hdb_ari/results/openset_detectors.txt  (+ summary.txt)
# If approach 3 already submitted / finished this CE run, nothing is trained again.
SEED_ARG=${2:-}
source "$(dirname "$0")/_common.sh" "$1"
for m in $MODELS; do
    train_run "$m" ce "OBJECTIVE=ce" > /dev/null
    echo "  -> approach 1 result: $(exp_of "$m" ce)/results/openset_detectors.txt"
done
footer
