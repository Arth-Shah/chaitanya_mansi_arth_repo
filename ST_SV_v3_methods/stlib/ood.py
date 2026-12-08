"""
Unseen-generator detectors (rejection scores) + the dev/eval metrics.

Detectors: knn (default), nsd, msp, maxlogit, energy -- see make_detector().
All return ood_score with HIGH = unseen; the threshold is set at the dev EER point.

NSD (REFD):

NSD in-domain score of a clip x:
    s(x) = mean_j < normalize(h_x), normalize(h_j) * conf_j >  *  conf_x,   conf = logsumexp(logits)
over the training clips j. The mean of dot products equals the dot product with the
mean, so we only keep one 160-dim vector instead of a (N_eval x N_train) matrix.

s(x) is HIGH for known systems. We use ood_score = -s(x), so HIGH = unseen system.
(The old ood_detector.py used s(x) directly as the OOD score, i.e. the wrong sign,
which pushes its EER above 50%.)
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve


class NSD:
    def fit(self, train_hidden, train_logits):
        h = F.normalize(torch.as_tensor(train_hidden, dtype=torch.float64), dim=-1)
        conf = torch.logsumexp(torch.as_tensor(train_logits, dtype=torch.float64), dim=1)
        self.center = (h * conf[:, None]).mean(dim=0)
        return self

    def ood_score(self, hidden, logits):
        h = F.normalize(torch.as_tensor(hidden, dtype=torch.float64), dim=-1)
        conf = torch.logsumexp(torch.as_tensor(logits, dtype=torch.float64), dim=1)
        return (-(h @ self.center) * conf).numpy()


class KNN:
    """Deep-KNN OOD score (Sun et al., ICML 2022): cosine distance from a clip's fingerprint to
    its k-th nearest TRAIN fingerprint. Uses fingerprints only, so it works for every objective
    (also pairwise, which has no real class logits). HIGH = unseen."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, train_hidden, train_logits=None):
        self.bank = F.normalize(torch.as_tensor(train_hidden, dtype=torch.float32), dim=-1)
        return self

    def ood_score(self, hidden, logits=None, chunk=2048):
        h = F.normalize(torch.as_tensor(hidden, dtype=torch.float32), dim=-1)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        bank = self.bank.to(dev)
        k = min(self.k, len(bank))
        out = []
        for i in range(0, len(h), chunk):
            sim = h[i:i + chunk].to(dev) @ bank.T
            out.append((1 - sim.topk(k, dim=1).values[:, -1]).cpu())
        return torch.cat(out).double().numpy()


class MSP:
    """Maximum softmax probability (Hendrycks & Gimpel 2017). ood_score = -max softmax."""

    def fit(self, train_hidden=None, train_logits=None):
        return self

    def ood_score(self, hidden, logits):
        return -torch.softmax(torch.as_tensor(logits, dtype=torch.float64), 1).max(1).values.numpy()


class MaxLogit:
    """Maximum logit (Hendrycks et al. 2022). ood_score = -max logit."""

    def fit(self, train_hidden=None, train_logits=None):
        return self

    def ood_score(self, hidden, logits):
        return -np.asarray(logits, dtype=np.float64).max(1)


class Energy:
    """Energy score (Liu et al. 2020). ood_score = -logsumexp(logits)."""

    def fit(self, train_hidden=None, train_logits=None):
        return self

    def ood_score(self, hidden, logits):
        return -torch.logsumexp(torch.as_tensor(logits, dtype=torch.float64), 1).numpy()


OOD_METHODS = ("knn", "nsd", "msp", "maxlogit", "energy")


def make_detector(name="knn", k=5):
    name = name.lower()
    if name == "knn":
        return KNN(k)
    if name == "nsd":
        return NSD()
    if name == "msp":
        return MSP()
    if name == "maxlogit":
        return MaxLogit()
    if name == "energy":
        return Energy()
    raise ValueError(f"OOD_METHOD must be one of {OOD_METHODS}, got {name}")


def eer_threshold(is_ood, ood_score):
    """EER and the threshold where it happens (predict unseen if ood_score >= threshold)."""
    fpr, tpr, thr = roc_curve(is_ood, ood_score)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    t = thr[i] if np.isfinite(thr[i]) else thr[min(i + 1, len(thr) - 1)]
    return float((fpr[i] + fnr[i]) / 2), float(t)


def compute_metrics(labels, logits, ood_score, threshold=None, loss_fn=None):
    """
    labels: class id for known systems, -1 for unseen systems.
    If threshold is None it is set at the EER point of THIS data (used on dev).

    Returns dict with
      ood_acc       known-vs-unseen accuracy at the threshold   (default model-selection metric)
      ood_eer, ood_auroc, threshold
      known_acc     source-system accuracy on known-system clips
      open_set_acc  every clip: known -> must be kept and get the right system,
                                unseen -> must be flagged as unseen
      val_loss      cross-entropy on known-system clips
    """
    labels = np.asarray(labels)
    logits = np.asarray(logits)
    is_ood = (labels < 0).astype(int)
    known = labels >= 0
    pred = logits.argmax(axis=1)
    m = {"n": int(len(labels)), "n_known": int(known.sum()), "n_unseen": int(is_ood.sum())}

    if known.any():
        m["known_acc"] = float((pred[known] == labels[known]).mean() * 100)
        lg = torch.as_tensor(logits[known], dtype=torch.float32)
        m["val_loss"] = float(F.cross_entropy(lg, torch.as_tensor(labels[known])).item())
    else:
        m["known_acc"] = m["val_loss"] = float("nan")

    if is_ood.any() and known.any():
        eer, thr = eer_threshold(is_ood, ood_score)
        if threshold is None:
            threshold = thr
        m["ood_eer"] = eer * 100
        m["ood_auroc"] = float(roc_auc_score(is_ood, ood_score) * 100)
    else:
        m["ood_eer"] = m["ood_auroc"] = float("nan")

    if threshold is not None:
        flagged = np.asarray(ood_score) >= threshold
        m["threshold"] = float(threshold)
        m["ood_acc"] = float((flagged == is_ood.astype(bool)).mean() * 100)
        correct = np.where(known, (~flagged) & (pred == labels), flagged)
        m["open_set_acc"] = float(correct.mean() * 100)
    else:
        m["threshold"] = m["ood_acc"] = m["open_set_acc"] = float("nan")
    return m
