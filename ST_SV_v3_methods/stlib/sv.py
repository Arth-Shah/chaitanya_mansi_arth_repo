"""
Source-verification (SV) metrics on fingerprints, the paper's style of score:

  take random pairs of clips; same source system = target, different = non-target;
  score = cosine similarity of the (centred) fingerprints;
  report EER and TPR at 1% / 0.1% FPR.

Works for known AND unseen systems (it only needs the system NAME of each clip),
so it measures how well the fingerprint generalises -- the thing DBSCAN relies on.
"""

import numpy as np
from sklearn.metrics import roc_curve


def sv_metrics(emb, systems, center=None, n_pairs=100000, seed=0):
    emb = np.asarray(emb, dtype=np.float64)
    if center is not None:
        emb = emb - center
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    codes, inv = np.unique(np.asarray(systems), return_inverse=True)
    groups = [g for g in (np.flatnonzero(inv == k) for k in range(len(codes))) if len(g) > 1]
    nan = {"sv_eer": float("nan"), "sv_tpr1": float("nan"), "sv_tpr01": float("nan")}
    if len(groups) < 2:
        return nan
    rng = np.random.default_rng(seed)
    sizes = np.array([len(g) for g in groups])
    gi = rng.integers(0, len(groups), n_pairs)
    a = np.array([g[i] for g, i in zip((groups[k] for k in gi), rng.integers(0, sizes[gi]))])
    b = np.array([g[i] for g, i in zip((groups[k] for k in gi), rng.integers(0, sizes[gi]))])
    ok = a != b
    tgt = np.sum(emb[a[ok]] * emb[b[ok]], 1)
    i, j = rng.integers(0, len(emb), n_pairs), rng.integers(0, len(emb), n_pairs)
    ok = inv[i] != inv[j]
    non = np.sum(emb[i[ok]] * emb[j[ok]], 1)
    if len(tgt) == 0 or len(non) == 0:
        return nan
    y = np.r_[np.ones(len(tgt)), np.zeros(len(non))]
    fpr, tpr, _ = roc_curve(y, np.r_[tgt, non])
    k = int(np.nanargmin(np.abs((1 - tpr) - fpr)))
    return {"sv_eer": float((fpr[k] + 1 - tpr[k]) / 2 * 100),
            "sv_tpr1": float(np.interp(0.01, fpr, tpr) * 100),
            "sv_tpr01": float(np.interp(0.001, fpr, tpr) * 100)}
