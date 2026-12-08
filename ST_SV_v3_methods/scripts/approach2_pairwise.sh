#!/usr/bin/env bash
# APPROACH 2 — pairwise verification (AASIST / WIN)
#   Train: Siamese BCE on the FFCosine score w·cos(h_a,h_b)+b; batches of 8 generators x 4 clips;
#          all same-generator pairs + the same number of different-generator pairs, chosen by MINING:
#            random | rival | hard | directional | all  (hard / directional use the CE run of the same
#            model and seed as TEACHER; it is trained first if it does not exist, and they wait for it)
#   Test:  cosine between fingerprints (random-pair SV EER + paper enrolment R=1,5), approach-1 table,
#          then HDBSCAN clustering of eval.
#
#   bash scripts/approach2_pairwise.sh aasist rival            # AASIST, rival mining, seed 688
#   bash scripts/approach2_pairwise.sh win all 2               # WIN, all four minings, seed 2
#   SMOKE=1 / DRY=1 / FORCE=1 / ALGO : see scripts/_common.sh
MINING_ARG=${2:-}
case "$MINING_ARG" in
    random|rival|hard|directional) MININGS=$MINING_ARG ;;
    all) MININGS="random rival hard directional" ;;
    *) echo "usage: bash $0 <aasist|win|both> <random|rival|hard|directional|all> [seed]"; exit 1 ;;
esac
SEED_ARG=${3:-}
source "$(dirname "$0")/_common.sh" "$1"
for m in $MODELS; do
    for mi in $MININGS; do
        if [[ $mi == hard || $mi == directional ]]; then
            ce=$(train_run "$m" ce "OBJECTIVE=ce")                # teacher: reuse or train it
            name=pair-$mi-teacher
            id=$(train_run "$m" "$name" "OBJECTIVE=pair,MINING=$mi,TEACHER=$(exp_of "$m" ce)/best_model.pth" "$ce")
        else
            name=pair-$mi
            id=$(train_run "$m" "$name" "OBJECTIVE=pair,MINING=$mi")
        fi
        cluster_run "$m" "$name" "$id"
    done
done
footer
