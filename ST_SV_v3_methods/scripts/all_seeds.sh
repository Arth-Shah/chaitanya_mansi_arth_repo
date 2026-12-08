#!/usr/bin/env bash
# Run one approach script for seeds 688, 1 and 2 (same arguments otherwise), e.g.
#   bash scripts/all_seeds.sh approach2_pairwise.sh aasist rival
#   bash scripts/all_seeds.sh approach3_global_ce.sh both
# Afterwards (all jobs finished):  python aggregate_seeds.py   -> agg/seed_avg.txt (mean ± std)
s=$1; shift
for seed in 688 1 2; do echo "== seed $seed"; bash "$(dirname "$0")/$s" "$@" "$seed"; done
