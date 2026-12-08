#!/usr/bin/env bash
# APPROACH 3 — global anchoring with softmax CE (AASIST / WIN)
#   Train: softmax CE over the 24 known generators (+ mixup); the class layer is thrown away after training.
#   Test:  cosine between fingerprints (random-pair SV EER + paper enrolment R=1,5), then HDBSCAN clustering.
#   The same run also gives approach 1 (closed-set + rejection) — it is trained only once.
#
#   bash scripts/approach3_global_ce.sh aasist         |  win 1  |  both
#   SMOKE=1 / DRY=1 / FORCE=1 / ALGO : see scripts/_common.sh
SEED_ARG=${2:-}
source "$(dirname "$0")/_common.sh" "$1"
for m in $MODELS; do
    id=$(train_run "$m" ce "OBJECTIVE=ce")
    cluster_run "$m" ce "$id"
done
footer
