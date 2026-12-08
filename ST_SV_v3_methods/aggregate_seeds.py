#!/usr/bin/env python
"""
Average the test results of every run over its seeds (mean ± std), for the paper tables.

Runs that differ only by seed are grouped automatically by folder name:
    exp/aasist_ce_sel-hdb_ari        (seed 688, the default -> no suffix)
    exp/aasist_ce_s1_sel-hdb_ari     (SEED=1)
    exp/aasist_ce_s2_sel-hdb_ari     (SEED=2)
        -> one row "aasist_ce_sel-hdb_ari", n_seeds = 3

What it reads from each run (nothing is recomputed, no GPU):
    best_info.json                                   best epoch + dev numbers
    results/summary.json                             EVAL: known acc, detector, open-set acc, SV EER/TPR, enrolment
    results/openset_detectors.csv                    EVAL: approach 1 with every detector
    embeddings/<ckpt>/cluster_<algo>_<subset>/       EVAL clustering: ARI, noise, purity, clusters,
        summary.json + clusters_eval.csv             generators discovered at purity >= 0.8

Usage (login node, conda active, from the project folder):
    python aggregate_seeds.py                                  # all runs in exp/
    python aggregate_seeds.py --filter win_                    # only run names containing "win_"
    python aggregate_seeds.py --ckpt last --algo hdbscan       # clustering of another checkpoint
Writes to agg/ :  per_run.csv (one row per seed run), seed_avg.csv (mean, std, n per metric),
                  seed_avg.txt (readable main table: mean ± std).
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED_RE = re.compile(r"_s(\d+)(?=_sel-|$)")

# (column name in the table, short header for the text table)
MAIN = [
    ("best_epoch", "ep"),
    ("eval_known_acc", "known"),
    ("eval_open_set_acc", "openset"),
    ("eval_ood_auroc", "AUROC"),
    ("eval_sv_eer", "svEER"),
    ("enrol_all_R1_eer", "EER R1"),
    ("enrol_all_R1_ndcf001", "nDCF R1"),
    ("enrol_all_R1_tpr_01", "TPR.1% R1"),
    ("enrol_all_R5_eer", "EER R5"),
    ("clu_unseen_ari", "ARI unseen"),
    ("clu_unseen_noise_frac", "noise"),
    ("clu_unseen_purity", "purity"),
    ("clu_unseen_discovered08", "disc@.8"),
    ("clu_flagged_ari", "ARI flag"),
]


def read_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def one_run(run, ckpt, algo):
    row = {}
    bi = read_json(run / "best_info.json")
    if bi:
        row["best_epoch"] = bi.get("epoch")
        for k in ("hdb_ari", "sv_eer", "known_acc", "ood_auroc"):
            if k in bi:
                row[f"dev_{k}"] = bi[k]
    sm = read_json(run / "results" / "summary.json")
    if sm and "eval" in sm:
        ev = sm["eval"]
        for k in ("known_acc", "ood_eer", "ood_auroc", "ood_acc", "open_set_acc",
                  "sv_eer", "sv_tpr1", "sv_tpr01"):
            if k in ev:
                row[f"eval_{k}"] = ev[k]
        for name, d in (ev.get("enrol") or {}).items():            # all_R1, unseen_R1, all_R5 ...
            for k in ("eer", "ndcf001", "tpr_001", "tpr_01", "tpr_1"):
                if k in d:
                    row[f"enrol_{name}_{k}"] = d[k]
    od = run / "results" / "openset_detectors.csv"
    if od.exists():
        t = pd.read_csv(od)
        for _, r in t[t.split == "eval"].iterrows():
            for k in ("open_set_acc", "auroc", "eer"):
                row[f"rej_{r.detector}_{k}"] = r[k]
    for sub in ("all", "flagged", "unseen"):
        d = run / "embeddings" / ckpt / f"cluster_{algo}_{sub}"
        s = read_json(d / "summary.json")
        if not s:
            continue
        te = s.get("test", {})
        for k, out in (("ari", "ari"), ("ami", "ami"), ("v_measure", "v"), ("noise_frac", "noise_frac"),
                       ("purity_clustered_only", "purity"), ("n_clusters", "n_clusters"),
                       ("ari_clustered_only", "ari_clustered")):
            if k in te:
                row[f"clu_{sub}_{out}"] = te[k]
        for k, v in (s.get("confound_nmi") or {}).items():
            row[f"clu_{sub}_nmi_{k}"] = v
        ce = d / "clusters_eval.csv"
        if ce.exists():
            c = pd.read_csv(ce)
            c = c[c.cluster >= 0]
            if "purity" in c and "top_system" in c:
                row[f"clu_{sub}_discovered08"] = c[c.purity >= 0.8].top_system.nunique()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_root", default="exp")
    ap.add_argument("--filter", default="", help="only runs whose folder name contains this text")
    ap.add_argument("--ckpt", default="best_model", help="which embeddings/<ckpt> clustering to read")
    ap.add_argument("--algo", default="hdbscan", help="hdbscan or dbscan")
    ap.add_argument("--out", default="agg")
    a = ap.parse_args()

    rows = []
    for run in sorted(Path(a.exp_root).iterdir()):
        if not run.is_dir() or a.filter not in run.name:
            continue
        if not (run / "results" / "summary.json").exists() and not (run / "best_info.json").exists():
            continue
        m = SEED_RE.search(run.name)
        seed = int(m.group(1)) if m else 688
        group = SEED_RE.sub("", run.name)
        r = {"group": group, "run": run.name, "seed": seed}
        r.update(one_run(run, a.ckpt, a.algo))
        rows.append(r)
    if not rows:
        raise SystemExit(f"no finished runs found in {a.exp_root}/ (filter '{a.filter}')")

    os.makedirs(a.out, exist_ok=True)
    per = pd.DataFrame(rows)
    per.to_csv(f"{a.out}/per_run.csv", index=False)

    metrics = [c for c in per.columns if c not in ("group", "run", "seed")]
    g = per.groupby("group")
    mean, std, n = g[metrics].mean(), g[metrics].std(ddof=1), g[metrics].count()
    avg = pd.concat({"mean": mean, "std": std, "n": n}, axis=1)
    avg.columns = [f"{m}__{s}" for s, m in avg.columns]
    avg.insert(0, "seeds", g.seed.apply(lambda s: ",".join(map(str, sorted(s)))))
    avg.insert(0, "n_seeds", g.size())
    avg.to_csv(f"{a.out}/seed_avg.csv")

    # readable main table
    cols = [(c, h) for c, h in MAIN if c in per.columns]
    lines = [f"mean ± std over seeds (std = sample std, ddof 1; '-' = only one seed). "
             f"Clustering: {a.ckpt}, {a.algo}. Numbers in %, except nDCF, ARI, noise, purity, disc@.8 (count).",
             ""]
    head = f"{'run':42s} {'seeds':>5s} " + " ".join(f"{h:>13s}" for _, h in cols)
    lines += [head, "-" * len(head)]
    for grp in mean.index:
        cells = []
        for c, _ in cols:
            mu, sd, k = mean.loc[grp, c], std.loc[grp, c], n.loc[grp, c]
            if pd.isna(mu):
                cells.append(f"{'n/a':>13s}")
            elif k < 2 or pd.isna(sd):
                cells.append(f"{mu:>9.3f} ± -  ")
            else:
                cells.append(f"{mu:>7.3f}±{sd:<5.3f}")
        lines.append(f"{grp:42s} {int(g.size()[grp]):>5d} " + " ".join(cells))
    lines += ["", "Columns: ep = best epoch (dev HDBSCAN ARI) | known = closed-set acc on known eval clips | "
              "openset = approach-1 open-set acc with the main detector | AUROC = unseen detection | "
              "svEER = random-pair SV EER | EER/nDCF/TPR R1, EER R5 = paper's enrolment protocol (all claims) | "
              "ARI/noise/purity/disc@.8 = clustering of truly unseen eval generators | ARI flag = detector-flagged subset.",
              f"All other metrics (every detector, unseen-only enrolment, NMI ...): {a.out}/seed_avg.csv"]
    open(f"{a.out}/seed_avg.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[DONE] {a.out}/per_run.csv  {a.out}/seed_avg.csv  {a.out}/seed_avg.txt")


if __name__ == "__main__":
    main()
