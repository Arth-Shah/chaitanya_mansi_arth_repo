"""
Claim-based enrolment protocol (Negroni et al.; used in Firc et al., Interspeech 2026, Sec. 3.2):

  * every generator ID in the split is a claim C
  * for each claim, R utterances are enrolled, sampled uniformly from that generator's clips
  * every remaining utterance is scored against every claim:
        score(x, C) = max over the R enrolled clips e of cos(h_x, h_e)      (R = 1: just the cosine)
  * trials: target if x comes from C, non-target otherwise
  * metrics: EER, nDCF_0.01 (P_tar = 0.01, C_miss = C_fa = 1, normalised so reject-all = 1),
             TPR at 0.01%, 0.1% and 1% FPR

Scores are the raw cosine of the fingerprints (no centring), as in the paper. For the pairwise
FFCosine head w*cos+b is a monotone map of cos, so EER / TPR are identical.

The enrolment draw is random, so it is repeated `draws` times (different enrolled clips) and
mean and std over the draws are reported. This does NOT replace the random-pair SV EER
(stlib/sv.py); both are reported.
"""

import numpy as np
from sklearn.metrics import roc_curve

P_TAR = 0.01


def _metrics(tgt, non):
    y = np.r_[np.ones(len(tgt)), np.zeros(len(non))]
    s = np.r_[tgt, non]
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    k = int(np.nanargmin(np.abs(fnr - fpr)))
    dcf = P_TAR * fnr + (1 - P_TAR) * fpr
    ndcf = float(dcf.min() / min(P_TAR, 1 - P_TAR))
    return {"eer": float((fpr[k] + fnr[k]) / 2 * 100), "ndcf001": ndcf,
            "tpr_001": float(np.interp(1e-4, fpr, tpr) * 100),
            "tpr_01": float(np.interp(1e-3, fpr, tpr) * 100),
            "tpr_1": float(np.interp(1e-2, fpr, tpr) * 100),
            "n_target": int(len(tgt)), "n_nontarget": int(len(non))}


def enrol_metrics(emb, systems, R=1, draws=5, seed=0):
    """emb: (N, D) fingerprints, systems: (N,) generator names. Returns mean/std over draws."""
    emb = np.asarray(emb, dtype=np.float32)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    systems = np.asarray(systems)
    claims = [s for s in np.unique(systems) if (systems == s).sum() > R]   # need >= 1 test clip left
    if len(claims) < 2:
        return None
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(draws):
        enrol_idx = np.stack([rng.choice(np.flatnonzero(systems == c), R, replace=False) for c in claims])
        is_enrol = np.zeros(len(systems), bool)
        is_enrol[enrol_idx.ravel()] = True
        test = np.flatnonzero(~is_enrol)
        E = emb[enrol_idx.ravel()]                                     # (C*R, D)
        S = (emb[test] @ E.T).reshape(len(test), len(claims), R).max(2)   # (Nt, C)
        target = systems[test][:, None] == np.asarray(claims)[None, :]
        runs.append(_metrics(S[target], S[~target]))
    keys = ["eer", "ndcf001", "tpr_001", "tpr_01", "tpr_1"]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out.update({f"{k}_std": float(np.std([r[k] for r in runs])) for k in keys})
    out.update({"R": R, "draws": draws, "n_claims": len(claims),
                "n_target": runs[0]["n_target"], "n_nontarget": runs[0]["n_nontarget"]})
    return out


def enrol_line(name, m):
    return (f"{name:14s} R={m['R']} | {m['n_claims']} claims | EER {m['eer']:.2f}±{m['eer_std']:.2f} | "
            f"nDCF0.01 {m['ndcf001']:.3f} | TPR@0.01%FPR {m['tpr_001']:.1f} | TPR@0.1%FPR {m['tpr_01']:.1f} | "
            f"TPR@1%FPR {m['tpr_1']:.1f}  (mean±std over {m['draws']} enrolment draws)")
