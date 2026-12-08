#!/usr/bin/env bash
# One-screen overview of where everything stands. Safe to run any time on the login node.
#   bash status.sh                    # default experiment exp/aasist_aam_sel-hdb_ari
#   EXP=exp/aasist_aam_e32_sel-hdb_ari bash status.sh
cd "$(dirname "$0")"
EXP=${EXP:-exp/aasist_aam_sel-hdb_ari}

line() { printf '\n==================== %s ====================\n' "$1"; }

line "1. JOBS IN THE QUEUE"
squeue -u "$USER" -o "%.8i %.14j %.8T %.10M %.20R" 2>/dev/null || echo "(squeue not available)"

line "2. NEWEST LOG FILES"
ls -t logs/*.out 2>/dev/null | head -4 | while read -r f; do
    echo "--- $f (last 4 lines)"
    tail -n 4 "$f"
done
err=$(ls -t logs/*.err 2>/dev/null | head -1)
if [[ -n $err ]] && grep -qiE "error|traceback" "$err"; then
    echo "--- $err contains an error:"; grep -iE -A2 "error|traceback" "$err" | tail -n 8
fi

line "3. TRAINING PROGRESS ($EXP/history.csv)"
if [[ -f $EXP/history.csv ]]; then
    python - "$EXP/history.csv" <<'PY'
import sys, pandas as pd
h = pd.read_csv(sys.argv[1])
cols = [c for c in ["epoch", "margin", "train_loss", "train_acc", "known_acc", "sv_eer", "sv_tpr01",
                    "hdb_ari", "hdb_noise", "hdb_purity", "hdb_setting", "minutes", "saved_best"] if c in h]
print(h[cols].round(3).to_string(index=False))
PY
else
    echo "not started yet"
fi

line "4. BEST CHECKPOINT ($EXP/best_info.json)"
[[ -f $EXP/best_info.json ]] && python -c "
import json; d = json.load(open('$EXP/best_info.json'))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})" || echo "none yet"

line "5. EVALUATION ($EXP/results/summary.txt)"
[[ -f $EXP/results/summary.txt ]] && cat "$EXP/results/summary.txt" || echo "not evaluated yet"
[[ -f $EXP/results/openset_detectors.txt ]] && { echo; grep -E "detector|^ *eval" "$EXP/results/openset_detectors.txt"; }

line "6. CLUSTERING ($EXP/embeddings/*/cluster_*)"
found=0
for f in "$EXP"/embeddings/*/cluster_*/report.txt; do
    [[ -f $f ]] || continue
    found=1
    echo "--- ${f#$EXP/embeddings/}"
    grep -E "^(chosen|EVAL)" "$f"
done
[[ $found == 1 ]] || echo "not clustered yet"
