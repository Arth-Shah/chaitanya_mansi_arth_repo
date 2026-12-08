> **ST_SV_v3_methods: read MANUAL.md** — it replaces this README (4 open-set approaches × AASIST / WIN,
> all settings, commands, outputs, tests). The text below is the v2 README, kept for reference.

# ST_SV_v2 — AAM-softmax source tracing, best epoch chosen by dev HDBSCAN ARI

What's new compared with ST_SV:

1. **After every epoch, HDBSCAN runs on the dev fingerprints** (dev holds known *and* unseen generators). It
   tries a small settings grid: projection none/LDA × selection eom/leaf × min_cluster_size 10/25 ×
   min_samples 5/10. The best **ARI** is kept as `hdb_ari`. That takes about 0.5–2 minutes per epoch.
2. **`best_model.pth` = the epoch with the highest dev HDBSCAN ARI** (`SELECT_METRIC=hdb_ari`).
   HDBSCAN can't pass gradients, so it doesn't change the weights. The AAM loss trains them, and the ARI
   decides which epoch's weights are kept. **Eval is never used for any choice.**
3. **HDBSCAN `leaf` mode**, in training and in `cluster_dbscan.py`. With AAM, the default (`eom`) mode tended to
   return a few big "family" clusters. `leaf` picks the small clusters at the bottom of the hierarchy.
4. The t-SNE title now names the right algorithm. `OUT_TAG` keeps older clustering reports instead of
   overwriting them.

```
run.sh            paths (your data) + settings          slurm_train.sh    train + evaluate (GPU job)
slurm_dbscan.sh   fingerprints + DBSCAN/HDBSCAN (GPU)   status.sh         one-screen overview, any time
train.py, evaluate.py, extract_embeddings.py, cluster_dbscan.py, stlib/ (model, AAM head, SV metric)
```

---

## Step 1 — Copy the zip to the HPC (on your PC)

Windows PowerShell, from the folder that holds the zip (for example `cd $HOME\Downloads`):

```powershell
scp ST_SV_v2.zip s202521004@10.100.71.161:/home/s202521004/data/
```

## Step 2 — Unzip and prepare (on the HPC)

```bash
ssh s202521004@10.100.71.161
cd /home/s202521004/data
unzip ST_SV_v2.zip
cd ST_SV_v2
sed -i 's/\r$//' *.sh *.py stlib/*.py     # remove Windows line endings
mkdir -p logs                             # REQUIRED: jobs write logs here
```

Your older `ST_SV` and `st_train_eval` folders aren't touched.

## Step 3 — Check paths and data (login node, CPU only, writes nothing)

```bash
module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate pytorch
bash run.sh check                         # expect: [CHECK] OK
```

## Step 4 — Smoke test (about 5–10 minutes)

```bash
sbatch --export=ALL,MAX_PER_CLASS=20,NUM_EPOCHS=1,EXP=exp/smoke slurm_train.sh
squeue -u $USER                           # wait until it disappears
grep -E "dev HDBSCAN|^Epoch|DONE" logs/train_<jobid>.out
tail -n 20 logs/train_<jobid>.err
```

Good sign: a `[INFO] dev HDBSCAN: ARI ...` line, an `Epoch 1: ... HDB ARI ...` line, and `[DONE] results in exp/smoke/results`.

## Step 5 — Full training + test (about 11 hours)

```bash
sbatch --export=ALL,BATCH_SIZE=32 slurm_train.sh                # -> exp/aasist_aam_sel-hdb_ari
```

Optional, with a 32-dim bottleneck:

```bash
sbatch --export=ALL,BATCH_SIZE=32,EMB_DIM=32 slurm_train.sh     # -> exp/aasist_aam_e32_sel-hdb_ari
```

If a job stops, continue it:

```bash
sbatch --export=ALL,STAGE=resume,BATCH_SIZE=32 slurm_train.sh
```

## Step 6 — Watch it while it runs

```bash
squeue -u $USER                                         # R = running, PD = waiting
bash status.sh                                          # everything on one screen
tail -f logs/train_<jobid>.out                          # one line per epoch (Ctrl+C = stop watching)
tail -f logs/train_<jobid>.err | tr '\r' '\n'           # live progress bar (updates every 60 s)
column -s, -t exp/aasist_aam_sel-hdb_ari/history.csv | less -S     # full epoch table, q = quit
```

Every epoch prints two lines:

```
[INFO] dev HDBSCAN: ARI 0.412 | noise 0.48 | purity 0.86 | 19 clusters | lda/leaf/mcs10/ms5 | 0.8 min
Epoch 7: ... SV EER 11.40 TPR@0.1% 24.3 | HDB ARI 0.412 | margin 0.200 | ... -> NEW BEST hdb_ari
```

- **HDB ARI:** dev clustering quality. Higher is better, and it decides `best_model.pth`.
- **noise / purity:** share of dev clips left unclustered / share of clustered clips that sit with their own
  generator.
- **SV EER, TPR@0.1%:** fingerprint verification (lower / higher is better). Logged for comparison only.
- **train loss** is large with AAM (scale 30); that's normal.

## Step 7 — Test results (written automatically when training ends)

```bash
cat exp/aasist_aam_sel-hdb_ari/results/summary.txt          # DEV and EVAL: accuracy, OOD, SV EER/TPR
cat exp/aasist_aam_sel-hdb_ari/best_info.json               # chosen epoch + its dev scores
cat exp/aasist_aam_sel-hdb_ari/results/eval_in_domain_report.txt
```

To run only the evaluation again: `sbatch --export=ALL,STAGE=evaluate slurm_train.sh`

## Step 8 — HDBSCAN (and DBSCAN) on eval

This runs on both checkpoints (`best_model`, `last`) and 3 subsets (`all`, NSD-`flagged`, truly `unseen`).
Settings are chosen on dev and applied once to eval.

```bash
sbatch --export=ALL,ALGO=hdbscan slurm_dbscan.sh            # only HDBSCAN (eom + leaf)
sbatch slurm_dbscan.sh                                      # DBSCAN + HDBSCAN
```

To start it automatically when training finishes (`<trainjobid>` is the number `sbatch` printed in Step 5):

```bash
sbatch --dependency=afterok:<trainjobid> --export=ALL,ALGO=hdbscan slurm_dbscan.sh
```

To re-cluster your **previous AAM run** with the new `leaf` mode (no retraining; the old reports are kept):

```bash
sbatch --export=ALL,EXP=../ST_SV/exp/aasist_aam,ALGO=hdbscan,OUT_TAG=_leaf slurm_dbscan.sh
```

Watch it with `tail -f logs/cluster_<jobid>.out`, or `bash status.sh`.

## Step 9 — Where the outputs are

```
exp/aasist_aam_sel-hdb_ari/
  history.csv                      every epoch: SV EER, hdb_ari, hdb_noise, hdb_purity, hdb_setting, ...
  best_model.pth, best_info.json   epoch with the highest dev HDBSCAN ARI
  last.pth, checkpoint/epoch_XX.pth
  results/summary.txt              DEV + EVAL scores
  embeddings/<best_model|last>/cluster_<algo>_<subset>/
      report.txt                   start here
      clusters_eval.csv            each cluster: size, main generator, purity, what's mixed in
      systems_eval.csv             each generator: noise share, main cluster, merged with whom
      assignments_eval.csv         clip -> cluster (-1 = noise)
      tune_dev.csv                 every setting tried on dev (now including the "selection" column)
      tsne_eval.png
logs/train_<id>.out|err, logs/cluster_<id>.out|err
```

To copy results to your PC, run this **in PowerShell on the PC**:

```powershell
scp -r s202521004@10.100.71.161:/home/s202521004/data/ST_SV_v2/exp/aasist_aam_sel-hdb_ari/results .
scp -r s202521004@10.100.71.161:/home/s202521004/data/ST_SV_v2/exp/aasist_aam_sel-hdb_ari/embeddings/best_model/cluster_hdbscan_flagged .
```

## Step 10 — Compare with the earlier runs (HDBSCAN, flagged subset, eval)

| run | ARI | noise | purity |
|---|---|---|---|
| softmax, epoch 5 | 0.340 | 0.65 | 0.93 |
| softmax, epoch 30 | 0.309 | 0.63 | 0.85 |
| AAM, eom only (ST_SV) | 0.368 | 0.60 | 0.67 |

```bash
grep -h "^EVAL" exp/aasist_aam_sel-hdb_ari/embeddings/*/cluster_hdbscan_*/report.txt
```

## Settings (add to `--export=ALL,...`)

| variable | default | meaning |
|---|---|---|
| `SELECT_METRIC` | `hdb_ari` | also `sv_eer`, `sv_tpr01`, `ood_acc`, ... |
| `CLUSTER_EVERY` | 1 | dev HDBSCAN every N epochs (0 = off) |
| `CLUSTER_PER_CLASS` | 200 | dev clips per generator used for it |
| `HEAD` | `aam` | or `softmax` |
| `EMB_DIM` | 0 | bottleneck size, e.g. 32 |
| `AAM_MARGIN` / `AAM_SCALE` / `AAM_WARMUP` | 0.2 / 30 / 3 | |
| `BATCH_SIZE` / `NUM_EPOCHS` | 12 / 30 | 32 worked on rtx6000-fullgpu |
| `EXP` | `exp/aasist_aam_sel-hdb_ari` | output folder |
| `ALGO`, `CKPTS`, `SUBSETS`, `OUT_TAG` | both / `best_model last` / all three / empty | for `slurm_dbscan.sh` |

## If something fails

| symptom | fix |
|---|---|
| FAILED after 1–2 s, no log file | `mkdir -p logs`, and submit from inside `ST_SV_v2` |
| `CUDA out of memory` | `BATCH_SIZE=16` |
| `config.json not found` (cluster job) | training not finished, or wrong `EXP` |
| `$'\r': command not found` | run the `sed -i 's/\r$//' ...` line from Step 2 |
| cluster job cancelled midway | resubmit; finished fingerprints are reused |
