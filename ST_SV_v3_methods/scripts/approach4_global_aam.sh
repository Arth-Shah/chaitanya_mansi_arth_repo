#!/usr/bin/env bash
# APPROACH 4 — global anchoring + margin, AAM-softmax (AASIST / WIN)
#   Train: AAM-softmax over the 24 known generators (margin 0.2, scale 30, 3-epoch warm-up, + mixup).
#   Test:  cosine between fingerprints (random-pair SV EER + paper enrolment R=1,5), approach-1 table,
#          then HDBSCAN clustering.
#
#   bash scripts/approach4_global_aam.sh aasist        |  win 1  |  both
#   SMOKE=1 / DRY=1 / FORCE=1 / ALGO : see scripts/_common.sh
SEED_ARG=${2:-}
source "$(dirname "$0")/_common.sh" "$1"
for m in $MODELS; do
    id=$(train_run "$m" aam "OBJECTIVE=aam")
    cluster_run "$m" aam "$id"
done
footer
