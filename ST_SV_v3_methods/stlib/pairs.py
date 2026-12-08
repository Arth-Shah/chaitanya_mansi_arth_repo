"""
Pairwise verification training (OBJECTIVE=pair): batch sampler + trial (pair) mining.

Batches are P generators x K clips (BATCH_SIZE = P * K, K = PAIR_K, default 4).
Inside a batch:
  target pairs     = every pair of clips from the same generator            (P * K*(K-1)/2)
  non-target pairs = the same number, chosen by MINING (1:1 ratio, as in the paper)

MINING (the four trial-selection regimes of Firc et al., Interspeech 2026, Sec. 3.4):
  random       non-targets drawn uniformly from all different-generator pairs in the batch
  hard         "hardest" non-targets = highest similarity under a TEACHER model's fingerprints
               (TEACHER=<run>/best_model.pth). Without a teacher the current model is used
               (online hard mining). Batches also pair up generators the teacher finds similar,
               so that hard pairs exist in the batch.
  directional  coverage + similarity bands: the known generators are grouped by k-means on their
               prototypes (teacher, or the model from the previous epoch); each batch takes one
               generator from each group (global coverage); non-targets are drawn equally from
               the low / middle / high third of the similarity range (controlled bands).
  rival        50% of the non-targets are rival pairs (same architecture family or same voice,
               see stlib/rivals.py), the rest random. Batches pair up rivals so they exist.
"""

import numpy as np
import torch
import torch.nn.functional as F

MININGS = ("random", "hard", "directional", "rival")


class PKBatchSampler:
    """Yields lists of dataset indices: P classes x K clips. Its class choice can be updated
    between epochs (set_class_similarity / set_groups); __iter__ is called once per epoch."""

    def __init__(self, labels, P, K, mode="random", rival=None, seed=0, n_batches=None):
        self.labels = np.asarray(labels)
        self.classes = np.unique(self.labels[self.labels >= 0])
        self.by_class = {c: np.flatnonzero(self.labels == c) for c in self.classes}
        self.P, self.K = max(1, min(P, len(self.classes))), max(2, K)
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.n_batches = n_batches or max(1, len(self.labels) // (self.P * self.K))
        self.class_sim = None       # (C, C) similarity of class prototypes   (hard)
        self.groups = None          # list of arrays of class ids              (directional)
        self.rival = None if rival is None else np.asarray(rival, bool)        # (C, C)

    def set_class_similarity(self, sim):
        self.class_sim = np.asarray(sim)

    def set_groups(self, groups):
        self.groups = [np.asarray(g) for g in groups if len(g)]

    def __len__(self):
        return self.n_batches

    def _pick_classes(self):
        P, rng, C = self.P, self.rng, self.classes
        chosen = []
        if self.mode == "directional" and self.groups:
            order = rng.permutation(len(self.groups))
            chosen = [int(rng.choice(self.groups[g])) for g in order[:P]]
        elif self.mode in ("hard", "rival"):
            partner = self.class_sim if self.mode == "hard" else self.rival
            if partner is not None:
                # fill the batch with (class, its most similar class) or (class, a rival) pairs
                for c in rng.permutation(C):
                    c = int(c)
                    if len(chosen) + 2 > P:
                        break
                    if c in chosen:
                        continue
                    if self.mode == "hard":
                        cand = [int(j) for j in np.argsort(-partner[c]) if j != c and j not in chosen][:1]
                    else:
                        cand = [int(j) for j in np.flatnonzero(partner[c]) if j not in chosen]
                    if cand:
                        chosen += [c, int(rng.choice(cand))]
        rest = [int(c) for c in rng.permutation(C) if int(c) not in chosen]
        chosen = (chosen + rest)[:P]
        return chosen

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            for c in self._pick_classes():
                idx = self.by_class[c]
                batch += list(self.rng.choice(idx, self.K, replace=len(idx) < self.K))
            yield batch


def class_prototypes(hidden, labels, n_classes):
    h = F.normalize(torch.as_tensor(hidden, dtype=torch.float64), dim=-1)
    labels = torch.as_tensor(labels)
    P = torch.zeros(n_classes, h.shape[1], dtype=torch.float64)
    for c in range(n_classes):
        m = labels == c
        if m.any():
            P[c] = F.normalize(h[m].mean(0), dim=-1)
    return P.numpy()


def kmeans_groups(protos, n_groups, seed=0):
    from sklearn.cluster import KMeans
    n_groups = max(1, min(n_groups, len(protos)))
    lab = KMeans(n_groups, n_init=10, random_state=seed).fit_predict(protos)
    return [np.flatnonzero(lab == g) for g in range(n_groups)]


def mine_pairs(h_mine, y, mining, rival=None, rng=None):
    """h_mine: (B, D) fingerprints used to RANK pairs (teacher or current model, no gradient).
    y: (B,) class ids. Returns index tensors a, b, target labels t (1 = same generator) and the number of rival pairs."""
    rng = rng or np.random.default_rng()
    y = y.detach().cpu().numpy()
    B = len(y)
    iu, ju = np.triu_indices(B, k=1)
    same = y[iu] == y[ju]
    pos_a, pos_b = iu[same], ju[same]
    neg_a, neg_b = iu[~same], ju[~same]
    n = len(pos_a)
    if n == 0 or len(neg_a) == 0:
        return None
    n = min(n, len(neg_a))
    n_r = 0
    if mining in ("hard", "directional"):
        hm = F.normalize(h_mine.detach().float(), dim=-1)
        sim = (hm[torch.as_tensor(neg_a)] * hm[torch.as_tensor(neg_b)]).sum(1).cpu().numpy()
    if mining == "random":
        pick = rng.choice(len(neg_a), n, replace=False)
    elif mining == "hard":
        # hardest non-target of each anchor first, then the hardest remaining ones overall
        order = np.argsort(-sim)
        first, seen = [], set()
        for k in order:
            if neg_a[k] not in seen:
                seen.add(neg_a[k]); first.append(k)
        first = first[:n]
        fs = set(first)
        rest = [k for k in order if k not in fs]
        pick = np.array((first + rest)[:n])
    elif mining == "directional":
        q = np.quantile(sim, [1 / 3, 2 / 3])
        bands = [np.flatnonzero(sim <= q[0]), np.flatnonzero((sim > q[0]) & (sim <= q[1])),
                 np.flatnonzero(sim > q[1])]
        per = [n // 3 + (1 if i < n % 3 else 0) for i in range(3)]
        pick = []
        for band, m in zip(bands, per):
            pick += list(rng.choice(band, min(m, len(band)), replace=False))
        left = np.setdiff1d(np.arange(len(neg_a)), pick)
        if len(pick) < n:
            pick += list(rng.choice(left, n - len(pick), replace=False))
        pick = np.array(pick)
    elif mining == "rival":
        is_riv = np.asarray(rival, bool)[y[neg_a], y[neg_b]] if rival is not None \
            else np.zeros(len(neg_a), bool)
        riv, other = np.flatnonzero(is_riv), np.flatnonzero(~is_riv)
        n_r = min(n // 2, len(riv))
        pick = list(rng.choice(riv, n_r, replace=False)) if n_r else []
        pick += list(rng.choice(other, min(n - n_r, len(other)), replace=False))
        if len(pick) < n:   # not enough non-rival pairs: top up with leftover rivals
            left = np.setdiff1d(riv, pick)
            pick += list(rng.choice(left, n - len(pick), replace=False))
        pick = np.array(pick)
    else:
        raise ValueError(f"unknown MINING {mining}; choose from {MININGS}")
    a = np.r_[pos_a, neg_a[pick]]
    b = np.r_[pos_b, neg_b[pick]]
    t = np.r_[np.ones(len(pos_a)), np.zeros(len(pick))]
    return (torch.as_tensor(a), torch.as_tensor(b), torch.as_tensor(t, dtype=torch.float32), int(n_r))
