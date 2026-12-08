"""
Classification heads that sit on top of the 160-dim AASIST fingerprint.

  softmax : plain Linear -> softmax cross-entropy (the original setup = "global anchoring")
  pair    : pairwise verification (Siamese, FFCosine score + BCE), no class layer; see FFCosine
  aam     : Additive Angular Margin (ArcFace-style) softmax = global anchoring + margin
            (tier 5 in the open-set ranking). The 24 class "flags" become unit vectors and
            the true class must win by an extra angle `margin`, so each generator's clips
            are pulled into a tighter cone -> cleaner clusters / better cosine verification.

Optional bottleneck (emb_dim > 0): Linear(160 -> emb_dim) before the head. The bottleneck
output then IS the fingerprint (what NSD, verification and DBSCAN use).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

AAM_MARGIN = 0.2   # radians (~11.5 degrees)
AAM_SCALE = 30.0


class AAMSoftmax(nn.Module):
    """Additive Angular Margin (ArcFace-style) classifier -- tends to produce
    embeddings that generalize better to unseen classes at test time."""

    def __init__(self, in_dim, num_classes, margin=AAM_MARGIN, scale=AAM_SCALE):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim))
        nn.init.xavier_normal_(self.weight)
        self.scale = scale
        self.set_margin(margin)

    def set_margin(self, margin):
        """Used for margin warm-up (small margin in the first epochs, then the full one)."""
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, x, labels=None):
        x_norm = F.normalize(x, dim=-1)
        w_norm = F.normalize(self.weight, dim=-1)
        cosine = F.linear(x_norm, w_norm)

        # no labels (dev / eval / test) -> plain scaled cosine, no margin
        if labels is None or (labels < 0).all():
            return cosine * self.scale

        sine = torch.sqrt((1.0 - cosine ** 2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m          # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        valid = labels >= 0
        one_hot[valid] = F.one_hot(labels[valid], num_classes=cosine.shape[1]).float()

        logits = torch.where(one_hot.bool(), phi, cosine) * self.scale
        return logits


class FFCosine(nn.Module):
    """Pairwise scoring head of Firc et al. (Interspeech 2026): a learned affine map of cosine,
        s(a, b) = w * cos(h_a, h_b) + b     -> BCE-with-logits on same / different generator.

    There is no class layer. So that the closed-set + rejection tools (known_acc, NSD, MSP, energy)
    still work, the head also keeps one PROTOTYPE per known generator (mean of the train
    fingerprints, refreshed after every epoch and saved in the checkpoint). forward() then returns
    w * cos(h, prototype_c) + b for every class c, i.e. the pair score against each prototype.
    These prototype logits are NOT used by the loss."""

    def __init__(self, in_dim, num_classes, w_init=10.0, b_init=-5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(float(w_init)))
        self.b = nn.Parameter(torch.tensor(float(b_init)))
        self.register_buffer("protos", torch.zeros(num_classes, in_dim))

    def pair_logits(self, ha, hb):
        return self.w * F.cosine_similarity(ha, hb, dim=-1) + self.b

    @torch.no_grad()
    def set_prototypes(self, hidden, labels):
        hidden = torch.as_tensor(hidden, dtype=torch.float32, device=self.protos.device)
        labels = torch.as_tensor(labels, device=self.protos.device)
        h = F.normalize(hidden, dim=-1)
        for c in range(self.protos.shape[0]):
            m = labels == c
            if m.any():
                self.protos[c] = F.normalize(h[m].mean(0), dim=-1)

    def forward(self, x, labels=None):
        return self.w * F.linear(F.normalize(x, dim=-1), F.normalize(self.protos, dim=-1)) + self.b


def attach_head(classifier, in_dim, num_classes, head="softmax", emb_dim=0,
                margin=AAM_MARGIN, scale=AAM_SCALE):
    """
    Turns the model's own `out_layer` into a pass-through and adds
    `classifier.st_bottleneck` (optional) and `classifier.st_head`.
    They live INSIDE the classifier, so train.py's optimizer and the saved
    state_dict include them automatically.

    Returns True if the custom path is used, False for the untouched original model
    (head=softmax, emb_dim=0 -> old checkpoints still load).
    """
    if head == "softmax" and emb_dim <= 0:
        return False
    classifier.out_layer = nn.Identity()
    dim = in_dim
    if emb_dim > 0:
        classifier.st_bottleneck = nn.Linear(in_dim, emb_dim)
        dim = emb_dim
    if head == "aam":
        classifier.st_head = AAMSoftmax(dim, num_classes, margin, scale)
    elif head == "pair":
        classifier.st_head = FFCosine(dim, num_classes)
    else:
        classifier.st_head = nn.Linear(dim, num_classes)
    return True
