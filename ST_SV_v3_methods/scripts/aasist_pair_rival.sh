#!/usr/bin/env bash
# AASIST, pairwise verification with RIVAL mining only (training + test + HDBSCAN clustering).
#   bash scripts/aasist_pair_rival.sh          # seed 688   -> exp/aasist_pair-rival_sel-hdb_ari
#   bash scripts/aasist_pair_rival.sh 1        # seed 1     -> exp/aasist_pair-rival_s1_sel-hdb_ari
#   SMOKE=1 bash scripts/aasist_pair_rival.sh  # 1-epoch check first
exec bash "$(dirname "$0")/approach2_pairwise.sh" aasist rival "${1:-}"
