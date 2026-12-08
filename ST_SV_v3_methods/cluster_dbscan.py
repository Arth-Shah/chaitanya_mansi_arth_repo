"""
Cluster the AASIST fingerprints saved by extract_embeddings.py with DBSCAN (or HDBSCAN),
and measure how well the clusters match the true source systems.

Honest protocol (nothing is tuned on the split you report):
  1. FIT   split (train): centring + optional PCA / LDA projection are learned here
  2. TUNE  split (dev)  : eps / min_samples grid, best setting picked by --select
  3. TEST  split (eval) : the chosen setting is applied once and reported

Distances are cosine: every fingerprint is centred, projected, then scaled to length 1,
so Euclidean distance d and cosine similarity c are linked by d = sqrt(2 * (1 - c)).

Subsets (--subset):
  all      cluster every clip (known + unseen systems)
  flagged  only clips the NSD detector called UNSEEN  <- realistic "discover new generators"
  unseen   only clips that truly come from unseen systems (oracle upper bound)

Examples:
  python cluster_dbscan.py --emb_dir exp/aasist_best_ood/embeddings/best_model
  python cluster_dbscan.py --emb_dir ... --project none,pca,lda --subset flagged
  python cluster_dbscan.py --emb_dir ... --algo hdbscan --min_cluster_size 25,50,100
  python cluster_dbscan.py --emb_dir ... --eps 0.3,0.4,0.5 --min_samples 10   # fixed grid
"""

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             homogeneity_completeness_v_measure, normalized_mutual_info_score,
                             roc_curve)
from sklearn.neighbors import NearestNeighbors


def parse_args():
    p = argparse.ArgumentParser("DBSCAN / HDBSCAN source clustering")
    p.add_argument("--emb_dir", required=True)
    p.add_argument("--out", default=None, help="Default: <emb_dir>/cluster_<algo>_<subset>")
    p.add_argument("--fit_split", default="train")
    p.add_argument("--tune_split", default="dev")
    p.add_argument("--test_split", default="eval")
    p.add_argument("--subset", choices=("all", "flagged", "unseen"), default="all")
    p.add_argument("--project", default="none,pca,lda",
                   help="Comma list, each is tried: none | pca | lda")
    p.add_argument("--pca_dim", type=int, default=32)
    p.add_argument("--algo", choices=("dbscan", "hdbscan"), default="dbscan")
    p.add_argument("--eps", default="auto", help="'auto' (from k-distance quantiles + FPR) or a comma list "
                                                 "of Euclidean eps on unit vectors")
    p.add_argument("--min_samples", default="5,10,20")
    p.add_argument("--min_cluster_size", default="10,25,50,100", help="HDBSCAN only")
    p.add_argument("--hdb_selection", default="eom,leaf",
                   help="HDBSCAN only: eom (prefers big stable clusters) and/or leaf (smallest clusters at "
                        "the bottom of the tree; helps when generators sit inside bigger 'family' groups)")
    p.add_argument("--select", choices=("ari", "ami", "v_measure"), default="ari")
    p.add_argument("--max_per_class", type=int, default=-1,
                   help="Cap clips per system in tune/test (balances e.g. 7200 Bark clips). -1 = all")
    p.add_argument("--n_pairs", type=int, default=200000, help="Pairs per kind for the verification check")
    p.add_argument("--plot", action="store_true", help="Save k-distance and t-SNE plots (needs matplotlib)")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ----------------------------------------------------------------------------- data
def load_split(emb_dir, split):
    z = np.load(os.path.join(emb_dir, f"{split}.npz"))
    meta = pd.read_csv(os.path.join(emb_dir, f"{split}_meta.csv"), low_memory=False)
    return {"emb": z["emb"].astype(np.float64), "labels": z["labels"], "flagged": z["flagged"].astype(bool),
            "meta": meta, "system": meta["system"].astype(str).to_numpy()}


def take(d, mask):
    return {"emb": d["emb"][mask], "labels": d["labels"][mask], "flagged": d["flagged"][mask],
            "meta": d["meta"][mask].reset_index(drop=True), "system": d["system"][mask]}


def select_subset(d, subset, max_per_class, seed):
    if subset == "flagged":
        d = take(d, d["flagged"])
    elif subset == "unseen":
        d = take(d, d["labels"] < 0)
    if max_per_class > 0:
        rng = np.random.default_rng(seed)
        keep = np.zeros(len(d["system"]), bool)
        for s in np.unique(d["system"]):
            idx = np.flatnonzero(d["system"] == s)
            keep[rng.permutation(idx)[:max_per_class]] = True
        d = take(d, keep)
    return d


class Projector:
    """centre (train mean) -> optional PCA / LDA (fitted on train) -> L2 normalise."""

    def __init__(self, kind, pca_dim):
        self.kind, self.pca_dim = kind, pca_dim

    def fit(self, X, y):
        self.mean = X.mean(0)
        Xc = X - self.mean
        if self.kind == "pca":
            self.p = PCA(min(self.pca_dim, Xc.shape[1]), random_state=0).fit(Xc)
        elif self.kind == "lda":
            self.p = LinearDiscriminantAnalysis().fit(Xc, y)       # <= n_known - 1 dims
        else:
            self.p = None
        return self

    def __call__(self, X):
        Z = X - self.mean
        if self.p is not None:
            Z = self.p.transform(Z)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------- metrics
def cluster_metrics(true, pred):
    true = np.asarray(true)
    pred = np.asarray(pred)
    noise = pred < 0
    # noise points become their own singleton clusters, so dumping everything into noise is not rewarded
    pred_s = pred.copy()
    pred_s[noise] = pred.max(initial=-1) + 1 + np.arange(noise.sum())
    h, c, v = homogeneity_completeness_v_measure(true, pred_s)
    m = {"n_points": int(len(true)), "n_systems": int(len(np.unique(true))),
         "n_clusters": int(len(np.unique(pred[~noise]))), "noise_frac": float(noise.mean()),
         "ari": adjusted_rand_score(true, pred_s), "ami": adjusted_mutual_info_score(true, pred_s),
         "homogeneity": h, "completeness": c, "v_measure": v}
    if (~noise).sum() > 1:
        t, q = true[~noise], pred[~noise]
        m["ari_clustered_only"] = adjusted_rand_score(t, q)
        tab = pd.crosstab(q, t)
        m["purity_clustered_only"] = float(tab.max(1).sum() / tab.values.sum())
    else:
        m["ari_clustered_only"] = m["purity_clustered_only"] = float("nan")
    return m


def verification(Z, system, n_pairs, seed):
    """Cosine verification on random pairs: EER and TPR at strict FPR (paper-style check)."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(system, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(codes))]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return None
    gi = rng.integers(0, len(groups), n_pairs)
    a = np.array([rng.choice(groups[g]) for g in gi])
    b = np.array([rng.choice(groups[g]) for g in gi])
    ok = a != b
    tgt = np.sum(Z[a[ok]] * Z[b[ok]], 1)
    i, j = rng.integers(0, len(Z), n_pairs), rng.integers(0, len(Z), n_pairs)
    ok = inv[i] != inv[j]
    non = np.sum(Z[i[ok]] * Z[j[ok]], 1)
    y = np.r_[np.ones(len(tgt)), np.zeros(len(non))]
    fpr, tpr, thr = roc_curve(y, np.r_[tgt, non])
    k = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    out = {"eer": float((fpr[k] + 1 - tpr[k]) / 2 * 100)}
    for f in (0.01, 0.001):
        out[f"tpr@{f * 100:g}%fpr"] = float(np.interp(f, fpr, tpr) * 100)
        cos_thr = float(np.quantile(non, 1 - f))            # cosine above which only f of non-targets lie
        out[f"eps@{f * 100:g}%fpr"] = float(np.sqrt(max(2 * (1 - cos_thr), 0)))
    return out


# ----------------------------------------------------------------------------- clustering
def kdist(Z, k):
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    return np.sort(d[:, -1])


def run_dbscan_grid(Z, eps_list, min_samples):
    """One radius graph at the largest eps, re-used for every smaller eps."""
    G = NearestNeighbors(radius=max(eps_list)).fit(Z).radius_neighbors_graph(mode="distance")
    for e in sorted(eps_list):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield e, DBSCAN(eps=e, min_samples=min_samples, metric="precomputed").fit_predict(G)


def run_hdbscan(Z, mcs, ms, selection="eom"):
    from sklearn.cluster import HDBSCAN                      # scikit-learn >= 1.3
    return HDBSCAN(min_cluster_size=mcs, min_samples=ms, copy=True,
                   cluster_selection_method=selection).fit_predict(Z)


def describe(true, pred, meta, out_dir, split):
    """Per-cluster and per-system tables + confound check (does a cluster follow language/speaker?)."""
    df = pd.DataFrame({"system": true, "cluster": pred})
    rows = []
    for c, g in df[df.cluster >= 0].groupby("cluster"):
        vc = g.system.value_counts()
        rows.append({"cluster": c, "size": len(g), "n_systems": len(vc), "top_system": vc.index[0],
                     "purity": round(vc.iloc[0] / len(g), 3),
                     "composition": "; ".join(f"{s} ({n})" for s, n in vc.head(4).items())})
    clusters = pd.DataFrame(rows).sort_values("size", ascending=False)
    clusters.to_csv(os.path.join(out_dir, f"clusters_{split}.csv"), index=False)

    rows = []
    for s, g in df.groupby("system"):
        cl = g.cluster[g.cluster >= 0].value_counts()
        rows.append({"system": s, "n": len(g), "noise_frac": round((g.cluster < 0).mean(), 3),
                     "main_cluster": int(cl.index[0]) if len(cl) else -1,
                     "frac_in_main": round(cl.iloc[0] / len(g), 3) if len(cl) else 0.0,
                     "n_clusters_used": len(cl)})
    systems = pd.DataFrame(rows).sort_values("frac_in_main")
    # which other systems share this system's main cluster?
    main_share = {c: set(df[(df.cluster == c)].system) for c in systems.main_cluster.unique() if c >= 0}
    systems["shares_cluster_with"] = [", ".join(sorted(main_share.get(c, set()) - {s}))[:200]
                                      for s, c in zip(systems.system, systems.main_cluster)]
    systems.to_csv(os.path.join(out_dir, f"systems_{split}.csv"), index=False)

    out = meta[["path"]].copy()
    out["system"], out["cluster"] = true, pred
    out.to_csv(os.path.join(out_dir, f"assignments_{split}.csv"), index=False)

    conf = {}
    keep = pred >= 0
    if keep.sum() > 1:
        conf["system"] = normalized_mutual_info_score(true[keep], pred[keep])
        for col in meta.columns:
            if col in ("path", "system", "filename", "source_filename", "clip_index", "class_id"):
                continue
            v = meta[col]
            nun = v.nunique(dropna=True)
            categorical = (pd.api.types.is_object_dtype(v) or pd.api.types.is_string_dtype(v)
                           or pd.api.types.is_integer_dtype(v) or pd.api.types.is_bool_dtype(v))
            if 1 < nun <= 300 and categorical:
                conf[col] = normalized_mutual_info_score(v.astype(str).to_numpy()[keep], pred[keep])
    return clusters, systems, conf


def tsne_plot(Z, true, pred, path, seed, algo="DBSCAN"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Z))[:4000]
    P = TSNE(2, init="pca", random_state=seed,
             perplexity=max(2.0, min(30.0, (len(idx) - 1) / 3))).fit_transform(Z[idx])
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
    for a, lab, title in ((ax[0], true[idx], "true system"), (ax[1], pred[idx], f"{algo} cluster (grey = noise)")):
        codes, inv = np.unique(lab, return_inverse=True)
        cmap = plt.get_cmap("tab20")
        colors = np.array([cmap(k % 20) for k in inv])
        if title.startswith("DBSCAN"):
            colors[np.asarray(lab) == -1] = (0.8, 0.8, 0.8, 1)
        a.scatter(P[:, 0], P[:, 1], c=colors, s=4)
        a.set_title(f"t-SNE of fingerprints, coloured by {title}")
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(a):
    out_dir = a.out or os.path.join(a.emb_dir, f"cluster_{a.algo}_{a.subset}")
    os.makedirs(out_dir, exist_ok=True)
    fit = load_split(a.emb_dir, a.fit_split)
    tune = select_subset(load_split(a.emb_dir, a.tune_split), a.subset, a.max_per_class, a.seed)
    test = select_subset(load_split(a.emb_dir, a.test_split), a.subset, a.max_per_class, a.seed)
    print(f"[INFO] fit {len(fit['system'])} | tune {len(tune['system'])} ({len(set(tune['system']))} systems) "
          f"| test {len(test['system'])} ({len(set(test['system']))} systems) | subset {a.subset}")
    ms_list = [int(x) for x in a.min_samples.split(",")]
    report, grid_rows, best = [], [], None

    for kind in a.project.split(","):
        proj = Projector(kind, a.pca_dim).fit(fit["emb"], fit["system"])
        Zt, Zs = proj(tune["emb"]), proj(test["emb"])
        ver_t = verification(Zt, tune["system"], a.n_pairs, a.seed)
        ver_s = verification(Zs, test["system"], a.n_pairs, a.seed)
        line = f"[{kind}] dim {Zt.shape[1]}"
        if ver_s:
            line += (f" | {a.test_split} cosine verification EER {ver_s['eer']:.2f}% "
                     f"TPR@1%FPR {ver_s['tpr@1%fpr']:.1f}% TPR@0.1%FPR {ver_s['tpr@0.1%fpr']:.1f}%")
        print(line)
        report.append(line)

        if a.algo == "dbscan":
            for ms in ms_list:
                kd = kdist(Zt, ms)
                if a.eps == "auto":
                    eps_list = list(np.quantile(kd, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
                    if ver_t:
                        eps_list += [ver_t["eps@1%fpr"], ver_t["eps@0.1%fpr"]]
                    eps_list = sorted({round(float(e), 4) for e in eps_list if e > 0})
                else:
                    eps_list = [float(x) for x in a.eps.split(",")]
                if a.plot:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt
                    plt.figure(figsize=(6, 4))
                    plt.plot(kd)
                    plt.xlabel("points sorted by distance"); plt.ylabel(f"distance to {ms}-th neighbour")
                    plt.title(f"k-distance ({kind}, {a.tune_split}): the elbow is a good eps")
                    plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"kdist_{kind}_ms{ms}.png"), dpi=120)
                    plt.close()
                for e, pred in run_dbscan_grid(Zt, eps_list, ms):
                    m = cluster_metrics(tune["system"], pred)
                    grid_rows.append({"project": kind, "eps": e, "min_samples": ms, **m})
                    if best is None or m[a.select] > best["score"]:
                        best = {"score": m[a.select], "project": kind, "eps": e, "min_samples": ms}
        else:
            for sel in a.hdb_selection.split(","):
                for mcs in [int(x) for x in a.min_cluster_size.split(",")]:
                    for ms in ms_list:
                        pred = run_hdbscan(Zt, mcs, ms, sel)
                        m = cluster_metrics(tune["system"], pred)
                        grid_rows.append({"project": kind, "selection": sel, "min_cluster_size": mcs,
                                          "min_samples": ms, **m})
                        if best is None or m[a.select] > best["score"]:
                            best = {"score": m[a.select], "project": kind, "selection": sel,
                                    "min_cluster_size": mcs, "min_samples": ms}

    grid = pd.DataFrame(grid_rows).sort_values(a.select, ascending=False)
    grid.round(4).to_csv(os.path.join(out_dir, f"tune_{a.tune_split}.csv"), index=False)
    print(f"\n[TUNE] top settings on {a.tune_split} (by {a.select}):")
    cols = [c for c in ("project", "eps", "selection", "min_cluster_size", "min_samples", "n_clusters", "n_systems",
                        "noise_frac", "ari", "ami", "v_measure", "purity_clustered_only") if c in grid]
    print(grid[cols].head(10).round(3).to_string(index=False))

    # ---- apply the chosen setting once to the test split
    proj = Projector(best["project"], a.pca_dim).fit(fit["emb"], fit["system"])
    Zs = proj(test["emb"])
    if a.algo == "dbscan":
        pred = DBSCAN(eps=best["eps"], min_samples=best["min_samples"]).fit_predict(Zs)
    else:
        pred = run_hdbscan(Zs, best["min_cluster_size"], best["min_samples"], best["selection"])
    m = cluster_metrics(test["system"], pred)
    clusters, systems, conf = describe(test["system"], pred, test["meta"], out_dir, a.test_split)
    if a.plot:
        try:
            tsne_plot(Zs, test["system"], pred, os.path.join(out_dir, f"tsne_{a.test_split}.png"), a.seed,
                      algo=a.algo.upper())
        except Exception as e:                     # a picture must never block the report
            print(f"[WARN] t-SNE plot skipped: {e}")

    lines = report + ["", f"chosen on {a.tune_split}: {best}",
                      f"{a.test_split.upper()} ({a.subset}): " + " | ".join(
                          f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items())]
    if conf:
        lines.append("NMI between clusters and each metadata column (system should be the highest; "
                     "if language/speaker/augmentation is close or higher, clusters follow that instead):")
        lines += [f"  {k:25s} {v:.3f}" for k, v in sorted(conf.items(), key=lambda kv: -kv[1])]
    lines += ["", "largest clusters:", clusters.head(15).to_string(index=False), "",
              "systems split most / merged most:", systems.head(15).to_string(index=False)]
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"chosen": best, "test": m, "confound_nmi": conf}, f, indent=2, default=float)
    print(f"\n[DONE] {out_dir}")


if __name__ == "__main__":
    main(parse_args())
