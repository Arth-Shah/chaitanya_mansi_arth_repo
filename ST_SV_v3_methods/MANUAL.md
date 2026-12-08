# ST_SV_v3_methods — manual

Four open-set source-tracing approaches × two backbones (AASIST, WIN; REFD also works), all
trained, selected, evaluated and clustered by the same pipeline. Built on ST_SV_v2.

| # | Approach | How it decides | Run that gives it |
|---|---|---|---|
| 1 | **Closed-set + rejection** | argmax over the 24 known generators; rejected as UNSEEN if the detector score passes the dev-EER threshold | **any** run (usually `OBJECTIVE=ce`), read `results/openset_detectors.txt` |
| 2 | **Pairwise verification** | Siamese training: FFCosine score `w·cos(h_a,h_b)+b`, BCE on same/different-generator pairs; pairs chosen by `MINING` | `OBJECTIVE=pair MINING=random / hard / directional / rival` |
| 3 | **Global anchoring (softmax CE)** | train softmax CE over 24 generators, throw the class layer away, compare fingerprints by cosine | `OBJECTIVE=ce` |
| 4 | **Global anchoring + margin (AAM)** | same, with AAM-softmax (margin 0.2, scale 30, 3-epoch warm-up) | `OBJECTIVE=aam` (default, = your v2 runs) |

**1 and 3 come from the same trained model** (they only differ at test time), so one `ce` run
gives both. You can also score the AAM or pairwise runs as approach 1 — every run writes the
closed-set + rejection table.

**What did not change:** `cluster_dbscan.py` and `slurm_dbscan.sh` are byte-for-byte the v2 files.
The fingerprint files they read (`embeddings/<ckpt>/*.npz`, `*_meta.csv`, `info.json`) have the
same format for every approach, so DBSCAN / HDBSCAN, their reports and the commands are as before.
Per-epoch dev HDBSCAN and selection by `hdb_ari` are also unchanged and apply to all approaches.

---

## 0. What is in the folder

```
run.sh              paths + ALL settings (OBJECTIVE, MINING, ...)   slurm_train.sh   train + evaluate (GPU job)
slurm_dbscan.sh     fingerprints + DBSCAN/HDBSCAN (UNCHANGED)        status.sh        one-screen overview
train.py            training + per-epoch dev check                   evaluate.py      test: all 4 approaches
extract_embeddings.py  fingerprints for clustering                   cluster_dbscan.py  (UNCHANGED)
stlib/heads.py      softmax / AAM / FFCosine (pairwise) heads        stlib/pairs.py   P×K sampler + 4 minings
stlib/rivals.py     rival generators from system names               stlib/enrol.py   claim-based enrolment (paper)
stlib/ood.py        detectors: knn, nsd, msp, maxlogit, energy       stlib/sv.py      random-pair SV EER (unchanged)
stlib/aasist.py, win.py, w2v2_aasist.py, data.py, engine.py          (unchanged)
tests/make_fake_data.py, tests/cpu_test.sh                           end-to-end test on CPU with fake audio
tests/hpc_smoke.sh                                                   submits a smoke test of all 12 combinations on the GPU cluster
submit_all.sh                                                        queues the full matrix (training + clustering, right order)
aggregate_seeds.py                                                   mean ± std over seeds of all test results -> agg/
scripts/approach{1,2,3,4}_*.sh, aasist_pair_rival.sh, all_seeds.sh   one script per approach (section 4a)
```

Changed vs v2: `stlib/heads.py`, `stlib/models.py`, `stlib/ood.py`, `train.py`, `evaluate.py`,
`extract_embeddings.py`, `run.sh`. New: `stlib/pairs.py`, `stlib/rivals.py`, `stlib/enrol.py`, `submit_all.sh`, `aggregate_seeds.py`, `tests/`.
`status.sh` also prints the closed-set + rejection table.

---

## 1. Setup on the HPC (once)

On your PC (PowerShell, in the folder with the zip):
```powershell
scp ST_SV_v3_methods.zip s202521004@10.100.71.161:/home/s202521004/data/
```
On the HPC:
```bash
ssh s202521004@10.100.71.161
cd /home/s202521004/data
unzip ST_SV_v3_methods.zip            # new folder; ST_SV_v2 is not touched
cd ST_SV_v3_methods
sed -i 's/\r$//' *.sh *.py *.md stlib/*.py tests/*.py tests/*.sh scripts/*.sh
mkdir -p logs                          # REQUIRED, jobs write their logs here

# every new login: activate the environment (needed for check / status.sh)
module load anaconda3-2025-12-2
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate pytorch

bash run.sh check                      # expect [CHECK] OK + clip/system counts (no GPU, writes nothing)
```
Paths are at the top of `run.sh` (same as v2). Always submit jobs **from inside this folder**.

Optional, to reuse your v2 AASIST-AAM run (e.g. as a teacher, or to cluster it again):
```bash
mkdir -p exp
ln -s ../../ST_SV_v2/exp/aasist_aam_sel-hdb_ari exp/aasist_aam_sel-hdb_ari
# give that run the new test tables (closed-set + rejection with every detector, enrolment R=1,5);
# it rewrites its results/ folder (same numbers as before + the new files), no retraining:
sbatch --export=ALL,EXP=exp/aasist_aam_sel-hdb_ari,STAGE=evaluate slurm_train.sh
```

---

## 2. Settings (add them to `--export=ALL,...`)

| Setting | Values (default **bold**) | Meaning |
|---|---|---|
| `MODEL_TYPE` | **aasist** / win / refd | backbone |
| `OBJECTIVE` | ce / **aam** / pair | training objective (approaches above). Old `HEAD=softmax/aam` still works |
| `MINING` | **random** / hard / directional / rival | pairwise only: how non-target pairs are chosen |
| `TEACHER` | empty / `exp/<run>/best_model.pth` | pairwise only: model whose fingerprints rank pairs (hard, directional). Empty = the model being trained |
| `PAIR_K` | **4** | pairwise only: clips per generator in a batch → `BATCH_SIZE/PAIR_K` generators per batch |
| `BATCH_SIZE` | **32** (every model and objective) | clips per step (ce/aam: mixup doubles it to 64 through the network). v2 defaulted to 12 for AASIST; your full v2 run used 32, so 32 is now the default for all runs |
| `MIXUP` | **1** / 0 | ce / aam only (pairwise is always without mixup). `MIXUP=0` = control with the same augmentation as pairwise |
| `EMB_DIM` | **0** / 10 / 32 ... | trained linear bottleneck; its output becomes the fingerprint (paper's 10-dim control: `EMB_DIM=10`) |
| `SEED` | **688** / any | random seed; a non-default seed adds `_s<seed>` to the folder name |
| `OOD_METHOD` | **knn** / nsd / msp / maxlogit / energy | unseen detector: per-epoch dev check, main line of the test, and the `flagged` subset for clustering |
| `KNN_K` | **5** | k of the KNN detector |
| `SELECT_METRIC` | **hdb_ari** / sv_eer / sv_tpr01 / ood_auroc / known_acc / ... | which dev number picks `best_model.pth` |
| `ENROL_R` | **1,5** | enrolment sizes R for the paper protocol |
| `ENROL_DRAWS` | **5** | random enrolment draws per R (mean ± std reported) |
| `STAGE` | **all** / train / resume / evaluate / check | what `slurm_train.sh` does |
| `MODEL_PATH` | empty / `exp/<run>/last.pth` ... | evaluate another checkpoint (results go to `results_<name>/`) |
| `NUM_EPOCHS`, `MAX_PER_CLASS`, `EXP`, `AAM_MARGIN`, `AAM_SCALE`, `AAM_WARMUP`, `CLUSTER_EVERY` | as in v2 | |

**Output folder** (`EXP`) is named automatically:
`exp/<model>_<objective>[ -<mining>][-teacher][_e<dim>][_nomix][_s<seed>]_sel-<metric>`, e.g.
`exp/aasist_ce_sel-hdb_ari`, `exp/win_pair-rival_sel-hdb_ari`, `exp/aasist_pair-hard-teacher_sel-hdb_ari`.
Set `EXP=...` yourself only if you want another name — and then use the same `EXP` for `status.sh`
and `slurm_dbscan.sh`.

**Detector note.** v2 used NSD; the default is now **KNN**, because pairwise models have no real
class layer and the same detector should be used for all four approaches. To reproduce a v2 number
exactly, add `OOD_METHOD=nsd`. Runs trained **before** this version (their `config.json` has no
detector entry, e.g. your v2 AASIST-AAM run) are evaluated and clustered with NSD automatically,
so their old numbers stay reproducible.

---

## 3. Smoke test first (≈ 10 min each; numbers mean nothing)

All 12 approach × backbone combinations at once (20 clips per generator, 1 epoch; HDBSCAN on the ce
and pair-rival runs of each backbone; the hard / directional jobs wait for the CE job, their teacher):
```bash
bash tests/hpc_smoke.sh                       # login node, conda active, from the project folder
grep -L DONE logs/train_*.out                 # jobs that did NOT finish (should print nothing new)
grep -h "^EVAL" exp/smoke3_*/results/summary.txt
grep -h "^EVAL" exp/smoke3_*/embeddings/best_model/cluster_hdbscan_*/report.txt
rm -rf exp/smoke3_*                           # afterwards
```
Or single smoke jobs:

```bash
sbatch --export=ALL,MAX_PER_CLASS=20,NUM_EPOCHS=1,OBJECTIVE=ce,EXP=exp/smoke_ce slurm_train.sh
sbatch --export=ALL,MAX_PER_CLASS=20,NUM_EPOCHS=1,OBJECTIVE=pair,MINING=rival,EXP=exp/smoke_pair slurm_train.sh
sbatch --export=ALL,MAX_PER_CLASS=20,NUM_EPOCHS=1,MODEL_TYPE=win,OBJECTIVE=pair,MINING=directional,EXP=exp/smoke_win_pair slurm_train.sh
grep -E "^Epoch|DONE|^EVAL|ENROL" logs/train_<jobid>.out
```

---

## 4. Full runs — one command per approach and model

### Everything at once (recommended)
`submit_all.sh` queues, per backbone, the 6 training runs + an HDBSCAN job after each one, with the
teacher runs (hard, directional) waiting for the CE run:
```bash
DRY=1 bash submit_all.sh                    # PRINTS the 24 sbatch commands, submits nothing: check them
bash submit_all.sh                          # AASIST + WIN, seed 688  (job ids -> logs/submitted_<date>.txt)
MODELS=aasist SKIP=aam bash submit_all.sh   # skip runs you already have (names: ce aam pair-random pair-rival pair-hard pair-directional)
SEED=1 bash submit_all.sh                   # another seed (folders end in _s1_sel-hdb_ari)
ALGO="hdbscan dbscan" bash submit_all.sh    # DBSCAN too in the clustering jobs
```
If a CE job fails, its hard / directional jobs stay pending with `DependencyNeverSatisfied`:
`scancel` them, fix, and resubmit those runs one by one (below).

### One run at a time
Each command = train 30 epochs + evaluate (`STAGE=all`). Write down every job id.

### AASIST
```bash
# approaches 1 + 3: softmax CE
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce slurm_train.sh                        # exp/aasist_ce_sel-hdb_ari
# approach 4: AAM (same as your v2 run; skip if you link the v2 run as above)
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=aam slurm_train.sh                       # exp/aasist_aam_sel-hdb_ari
# approach 2: pairwise, four minings
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=random slurm_train.sh                      # exp/aasist_pair-random_sel-hdb_ari
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=rival slurm_train.sh                       # exp/aasist_pair-rival_sel-hdb_ari
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=hard,TEACHER=exp/aasist_ce_sel-hdb_ari/best_model.pth slurm_train.sh
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=directional,TEACHER=exp/aasist_ce_sel-hdb_ari/best_model.pth slurm_train.sh
```

### WIN (same, with `MODEL_TYPE=win`)
```bash
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=ce slurm_train.sh                                         # exp/win_ce_sel-hdb_ari
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=aam slurm_train.sh                                        # exp/win_aam_sel-hdb_ari
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=pair,MINING=random slurm_train.sh
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=pair,MINING=rival slurm_train.sh
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=pair,MINING=hard,TEACHER=exp/win_ce_sel-hdb_ari/best_model.pth slurm_train.sh
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=pair,MINING=directional,TEACHER=exp/win_ce_sel-hdb_ari/best_model.pth slurm_train.sh
```

### Teacher runs must wait for the teacher
`hard` / `directional` with a `TEACHER` need that checkpoint to exist when the job **starts**.
Chain them with `--dependency`:
```bash
CE=$(sbatch --parsable --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce slurm_train.sh)
sbatch --dependency=afterok:$CE --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=hard,TEACHER=exp/aasist_ce_sel-hdb_ari/best_model.pth slurm_train.sh
sbatch --dependency=afterok:$CE --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=directional,TEACHER=exp/aasist_ce_sel-hdb_ari/best_model.pth slurm_train.sh
```
Which teacher? The paper uses a separately trained model; the CE run of the same backbone is the
natural choice (an AAM run, or the other backbone, also work — the teacher can be any trained run).
Without `TEACHER`, hard/directional use the model being trained (online mining) and the folder has
no `-teacher` in its name — that is a valid, cheaper variant, but report which one you used.

### Paper controls (optional)
```bash
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce,EMB_DIM=10 slurm_train.sh             # 10-dim bottleneck
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce,MIXUP=0 slurm_train.sh                # CE without mixup (= pairwise augmentation)
for s in 1 2; do sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce,SEED=$s slurm_train.sh; done   # 3 seeds with 688
```

### Resume a stopped run
Repeat **the same settings** and add `STAGE=resume`:
```bash
sbatch --export=ALL,MODEL_TYPE=win,OBJECTIVE=pair,MINING=rival,STAGE=resume slurm_train.sh
```

### Time (rough, one RTX 6000 GPU per job)
| Run | per epoch | 30 epochs + test |
|---|---|---|
| AASIST ce / aam | ≈ 20.6 min (measured, v2) | ≈ 11 h |
| AASIST pair (any mining) | ≈ 11–12 min (no mixup → half the clips per step; estimate) | ≈ 6–7 h |
| + TEACHER (hard / directional) | one pass over the train set at the start | + ≈ 5–10 min |
| WIN (any) | not measured yet: read `minutes` in the first epoch line of `logs/train_<id>.out`, × 30 | |
| clustering job (`slurm_dbscan.sh`, HDBSCAN, 2 checkpoints) | | ≈ 20–40 min |

One seed of AASIST = 2 × 11 h + 4 × 6.5 h ≈ **48 GPU-hours**. Both backbones × 3 seeds ≈ 6 × that
(WIN unknown). Wall time depends on how many GPUs the queue gives you at once: if all jobs of a seed
run in parallel, one seed of AASIST finishes in ≈ 11 h (CE) + 6.5 h (teacher runs wait for CE) ≈ 18 h.

---

## 4a. Per-approach scripts (simplest way to submit one thing)

`scripts/` has one script per approach. Each submits training + test and (except approach 1)
the HDBSCAN clustering behind it, for AASIST, WIN or both, and any seed:
```bash
bash scripts/approach1_closedset_reject.sh <aasist|win|both> [seed]              # CE run, read results/openset_detectors.txt
bash scripts/approach2_pairwise.sh <aasist|win|both> <random|rival|hard|directional|all> [seed]
bash scripts/approach3_global_ce.sh <aasist|win|both> [seed]                     # CE run + clustering
bash scripts/approach4_global_aam.sh <aasist|win|both> [seed]                    # AAM run + clustering
bash scripts/aasist_pair_rival.sh [seed]                                         # AASIST + rival mining only
bash scripts/all_seeds.sh <script> <args...>                                     # the same for seeds 688, 1, 2
```
Examples:
```bash
bash scripts/aasist_pair_rival.sh                        # exp/aasist_pair-rival_sel-hdb_ari
bash scripts/approach2_pairwise.sh win hard 1            # trains exp/win_ce_s1_... first if needed, hard waits for it
bash scripts/all_seeds.sh approach4_global_aam.sh both   # AAM, both backbones, 3 seeds
SMOKE=1 bash scripts/approach2_pairwise.sh both all      # 1-epoch check, folders exp/smoke_*
DRY=1 bash scripts/approach3_global_ce.sh both           # print the sbatch commands only
```
Safe to run twice: each run folder remembers its job id (`.jobid`, `.clujobid`). A finished run is
skipped, a queued/running one is reused (later jobs wait for it), a failed or cancelled one is
submitted again. So approaches 1 and 3 share **one** CE training, and pairwise hard/directional reuse
the CE run of the same model and seed as their teacher (and train it first if it is missing).
`FORCE=1` submits again regardless; `ALGO="hdbscan dbscan"` adds DBSCAN.

## 4b. One by one: the complete order for one backbone and one seed

Exactly what `submit_all.sh` does, as single commands (replace `aasist` by `win` for WIN). Each block:
submit training, note the job id, queue its clustering behind it.
```bash
# 1. CE (approaches 1 + 3) — also the teacher for steps 5, 6
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce slurm_train.sh                       # -> job id A
sbatch --dependency=afterok:A --export=ALL,EXP=exp/aasist_ce_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
# 2. AAM (approach 4)
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=aam slurm_train.sh                      # -> B
sbatch --dependency=afterok:B --export=ALL,EXP=exp/aasist_aam_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
# 3. pairwise random
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=random slurm_train.sh       # -> C
sbatch --dependency=afterok:C --export=ALL,EXP=exp/aasist_pair-random_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
# 4. pairwise rival
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=rival slurm_train.sh        # -> D
sbatch --dependency=afterok:D --export=ALL,EXP=exp/aasist_pair-rival_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
# 5. pairwise hard (teacher = CE of step 1: start after A, or right away if A has finished)
sbatch --dependency=afterok:A --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=hard,TEACHER=exp/aasist_ce_sel-hdb_ari/best_model.pth slurm_train.sh   # -> E
sbatch --dependency=afterok:E --export=ALL,EXP=exp/aasist_pair-hard-teacher_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
# 6. pairwise directional (same teacher)
sbatch --dependency=afterok:A --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=directional,TEACHER=exp/aasist_ce_sel-hdb_ari/best_model.pth slurm_train.sh   # -> F
sbatch --dependency=afterok:F --export=ALL,EXP=exp/aasist_pair-directional-teacher_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
```
Without `--dependency`, a job starts as soon as a GPU is free; then submit step 5/6 only after
`exp/aasist_ce_sel-hdb_ari/best_model.pth` exists, and the clustering only after its training
printed `[DONE]`. Only one run at a time? Just wait for each job to finish before the next command.

## 4c. Three seeds and the average

Seed 688 is the default (no suffix in the folder name). Add two more seeds by adding `SEED=1` and
then `SEED=2` to **every** command of 4b (training and clustering) and `_s1` / `_s2` to every
folder name, including the teacher path:
```bash
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=ce,SEED=1 slurm_train.sh                # -> exp/aasist_ce_s1_sel-hdb_ari
sbatch --dependency=afterok:<id> --export=ALL,EXP=exp/aasist_ce_s1_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
sbatch --export=ALL,MODEL_TYPE=aasist,OBJECTIVE=pair,MINING=hard,SEED=1,TEACHER=exp/aasist_ce_s1_sel-hdb_ari/best_model.pth slurm_train.sh
...
# or the whole seed at once:
SEED=1 bash submit_all.sh ;  SEED=2 bash submit_all.sh
```
The seed changes the weight initialisation, batch order, crops and mixup (everything random in
training). Data, splits and settings stay the same.

When all runs are finished (training + clustering):
```bash
python aggregate_seeds.py                      # every run in exp/, grouped over seeds
python aggregate_seeds.py --filter win_        # only WIN runs
python aggregate_seeds.py --ckpt last          # clustering of last.pth instead of best_model
cat agg/seed_avg.txt
```
It groups folders that differ only in `_s<seed>` and writes to `agg/`:
- `seed_avg.txt`: the main table, mean ± std per run (best epoch, known acc, open-set acc, AUROC,
  SV EER, enrolment EER / nDCF / TPR@0.1 % for R = 1 and EER for R = 5, unseen-clustering ARI, noise, purity,
  generators discovered at purity ≥ 0.8, flagged ARI);
- `seed_avg.csv`: every metric (each detector, unseen-only enrolment, NMI ...) as `<metric>__mean`,
  `__std`, `__n`;
- `per_run.csv`: the same metrics for every single run (for your own plots or bootstrap).
Check the `seeds` column: it should say 3 for every row. A row with fewer seeds means a run or its
clustering is missing. Nothing is recomputed, it only reads the files the jobs wrote, so it runs on
the login node in seconds.

## 5. Test results (written automatically when training ends)

`exp/<run>/results/`:

| File | Approach | What it shows |
|---|---|---|
| `summary.txt` | all | DEV / EVAL line: known-system accuracy, unseen detection with `OOD_METHOD`, open-set accuracy, random-pair SV EER / TPR, then the enrolment block |
| `openset_detectors.txt` / `.csv` | **1** | closed-set + rejection with **every** detector (knn, nsd, msp, maxlogit, energy): AUROC, EER, OOD accuracy, **open-set accuracy**, threshold from dev |
| `enrol.txt` | **2, 3, 4** | paper's claim-based protocol, R = 1 and 5: EER, nDCF0.01, TPR@0.01 %, 0.1 %, 1 % FPR, for all systems and for unseen systems only |
| `summary.json` | all | everything above, machine-readable |
| `*_in_domain_report.txt`, `*_ood_report.txt`, `*_predictions.csv` | 1 | as in v2 (predictions use the main detector) |

```bash
cat exp/<run>/results/summary.txt
cat exp/<run>/results/openset_detectors.txt
cat exp/<run>/results/enrol.txt
cat exp/<run>/best_info.json              # dev numbers of the chosen epoch
```

**Paper's Table 1 columns** = `enrol.txt`, line `EVAL all R=1` (EER, nDCF0.01, TPR@0.01%, TPR@0.1%).
For cross-dataset (STOPA etc.), see section 7.

Evaluate again without training (e.g. another detector as main line, or another checkpoint):
```bash
sbatch --export=ALL,EXP=exp/win_ce_sel-hdb_ari,STAGE=evaluate,OOD_METHOD=msp slurm_train.sh
sbatch --export=ALL,EXP=exp/win_ce_sel-hdb_ari,STAGE=evaluate,MODEL_PATH=exp/win_ce_sel-hdb_ari/last.pth slurm_train.sh   # -> results_last/
```
(With `STAGE=evaluate`, `EXP` must be given or the same settings repeated, so `run.sh` finds the folder.)

---

## 6. Clustering (DBSCAN / HDBSCAN) — unchanged, works for every run

Queue it right after a training job; it starts when training + evaluation succeeded:
```bash
TR=$(sbatch --parsable --export=ALL,MODEL_TYPE=win,OBJECTIVE=pair,MINING=rival slurm_train.sh)
sbatch --dependency=afterok:$TR --export=ALL,EXP=exp/win_pair-rival_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
```
or later, for a finished run:
```bash
sbatch --export=ALL,EXP=exp/aasist_ce_sel-hdb_ari,ALGO=hdbscan slurm_dbscan.sh
sbatch --export=ALL,EXP=exp/aasist_ce_sel-hdb_ari,ALGO=dbscan slurm_dbscan.sh
sbatch --export=ALL,EXP=exp/aasist_ce_sel-hdb_ari,ALGO=hdbscan,CKPTS="checkpoint/epoch_10 checkpoint/epoch_20" slurm_dbscan.sh
grep -h "^EVAL" exp/*/embeddings/best_model/cluster_hdbscan_*/report.txt
```
Everything about `slurm_dbscan.sh` is as in v2 (`ALGO`, `CKPTS`, `SUBSETS`, `OUT_TAG`, `MAX_PER_CLASS`).
The `flagged` subset uses the run's own detector (KNN by default); force another one with
`OOD_METHOD=nsd` in `--export` (delete `embeddings/<ckpt>/` first, because fingerprints are only
extracted once — `info.json` marks them done).

---

## 7. Cross-dataset test (ASVspoof 2019, STOPA, ...)

The test split can be swapped without editing files:
```bash
sbatch --export=ALL,EXP=exp/aasist_ce_sel-hdb_ari,STAGE=evaluate,EVAL_DIR=/path/stopa/audio,EVAL_CSV=/path/stopa/meta.csv slurm_train.sh
```
For clustering on another dataset, use a separate run folder copy or `OUT_TAG`, because
`embeddings/<ckpt>/` holds the MLAAD fingerprints (delete or rename it first).

---

## 8. Watch progress

```bash
EXP=exp/win_pair-rival_sel-hdb_ari bash status.sh   # queue, logs, epoch table, best epoch, results, clusters
tail -f logs/train_<jobid>.out                       # one line per epoch
tail -f logs/train_<jobid>.err | tr '\r' '\n'        # progress bar
squeue -u $USER ; scancel <jobid>
```
For pairwise runs, `train_acc` in the epoch line / `history.csv` is **pair accuracy** (score > 0
↔ same generator), and `margin` is 0. `known_acc`, `ood_*`, `sv_*`, `hdb_*` mean the same for all
approaches. `rival_map.txt` (pairwise) lists the family / voice / rivals of each known generator —
check it once.

---

## 9. How each approach is implemented (for the paper's method section)

**Global anchoring (ce, aam).** As in v2: backbone → fingerprint (AASIST 160-d, WIN 64-d, or
bottleneck output) → linear softmax head (ce) or AAM head (aam), cross-entropy over the 24 known
generators, mixup on the waveform (unless `MIXUP=0`), frequency masking for AASIST. Verification
uses cosine between fingerprints; the head is not used.

**Pairwise verification (pair).** Batches are P generators × K clips (default 8 × 4 = 32).
Target pairs = all same-generator pairs in the batch (P·K(K−1)/2 = 48); the same number of
non-target pairs (1 : 1) is chosen by `MINING`; loss = BCE-with-logits on the FFCosine score
`w·cos(h_a, h_b) + b` (learned `w`, `b`; init 10, −5). No class layer is trained. Same optimizer,
learning-rate schedule, epochs and dev-based selection as ce / aam.
- `random`: non-targets uniformly from the different-generator pairs of the batch.
- `hard`: batches pair each generator with the generator the teacher finds most similar; for each
  anchor its most similar non-target (by the teacher's fingerprints) is taken first, then the
  hardest remaining ones.
- `directional`: k-means (k = P) on the generator prototypes; each batch takes one generator from
  each group (coverage of the whole space); non-targets are drawn equally from the low, middle
  and high third of their similarity range (similarity bands). This follows the paper's
  description; it is our implementation, not their code.
- `rival`: batches pair generators with a rival; 50 % of the non-targets are rival pairs
  (same architecture family or same voice, `stlib/rivals.py`, from the system names), the rest
  random; 1 : 1 kept.

For approach 1 the pairwise model needs class scores: after every epoch it stores one prototype
per known generator (mean train fingerprint, saved in the checkpoint), and the closed-set logits
are the FFCosine scores against these prototypes.

**Closed-set + rejection.** argmax of the logits over the known generators; a detector score
(`knn` = cosine distance to the k-th nearest train fingerprint; `nsd`; `msp`; `maxlogit`;
`energy`) above the dev-EER threshold → UNSEEN. Open-set accuracy = known clips kept with the right
generator + unseen clips rejected.

**Verification metrics.** (a) random-pair SV EER (v2, centred cosine, 100k target + 100k
non-target pairs); (b) the paper's claim-based enrolment: every generator is a claim, R clips
enrolled at random, all remaining clips scored against all claims by raw cosine (max over the R
enrolled clips), EER, nDCF0.01 (P_tar = 0.01, C_miss = C_fa = 1, reject-all = 1),
TPR@0.01/0.1/1 % FPR; mean ± std over `ENROL_DRAWS` random enrolments.

**Differences from the paper** (state them when comparing): their backbone is a frozen XLS-R +
MHFA, ours is AASIST / WIN trained end-to-end; their dev trial list is fixed, our selection uses dev
HDBSCAN ARI; the directional sampler is our reading of their description.

---

## 10. Test on CPU with fake audio (optional, any Linux machine)

```bash
bash tests/cpu_test.sh               # AASIST + WIN; MODELS=aasist for one backbone
rm -rf exp_test /tmp/st_fake         # afterwards
```
Makes fake audio in `/tmp/st_fake` and runs, for each backbone: `check`; `all` (train + evaluate) for
ce, aam, aam + bottleneck + no mixup, and pair with every mining (hard with a teacher); directional
with a teacher; `resume`; `evaluate` of `last.pth` with NSD; and the unchanged `slurm_dbscan.sh`
(HDBSCAN + DBSCAN) on four runs. It ends with `ALL TESTS PASSED`. 10 clips per generator, 1 epoch,
so only checks that every path runs. Batch sizes are tiny (AASIST 4, WIN 2; change with `AASIST_BS` / `WIN_BS`) so it fits in 8 GB RAM; about 1 h per backbone on 2 CPU cores.

---

## 11. If something fails

| Message | Fix |
|---|---|
| `No module named 'torch'` | activate conda (section 1) |
| `$'\r': command not found` | run the `sed` line of section 1 again |
| job ends in 1 s | `mkdir -p logs`, submit from inside the folder |
| `CUDA out of memory` | lower `BATCH_SIZE` (pairwise: keep it a multiple of `PAIR_K`) |
| `FileNotFoundError ... config.json` for TEACHER | teacher run not finished — use `--dependency=afterok:<id>` |
| `[SKIP] .../best_model.pth not found` in clustering | wrong `EXP` (copy the folder name from `ls exp`) |
| cuDNN errors | keep `DISABLE_CUDNN=1` (default) |
