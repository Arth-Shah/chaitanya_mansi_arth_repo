"""
The two source-tracing models, behind one interface.

  refd   : frozen wav2vec2-base -> hidden layer 5 features -> W2VAASIST
           (same as the REFD baseline, but features are computed on the fly from
           your augmented audio, so no .pt feature files are needed)
  aasist : raw-waveform AASIST (sinc filters on the audio)

Usage:
    inp = model.frontend(wav)                 # features (refd) or the waveform itself (aasist)
    hidden, logits = model.classify(inp, freq_aug=False)

Only `model.classifier` is trained and saved. Its state_dict is a plain W2VAASIST /
AASIST state_dict, so the old get_classification_metrics.py / ood_detector.py can
also load it.
"""

import torch
import torch.nn as nn

from stlib.aasist import build_aasist
from stlib.heads import AAM_MARGIN, AAM_SCALE, AAMSoftmax, FFCosine, attach_head
from stlib.w2v2_aasist import W2VAASIST
from stlib.win import WINSourceTracer

MODEL_TYPES = ("refd", "aasist", "win")
HEADS = ("softmax", "aam", "pair")   # pair = pairwise verification (FFCosine + BCE)
HIDDEN_DIM = 160   # 5 x 32, the AASIST / W2VAASIST last_hidden size


class Wav2Vec2Frontend(nn.Module):
    """Frozen wav2vec2; returns hidden_states[layer] shaped (B, 1, 768, frames)."""

    def __init__(self, name_or_path="facebook/wav2vec2-base", layer=5):
        super().__init__()
        from transformers import AutoFeatureExtractor, Wav2Vec2Model

        self.model = Wav2Vec2Model.from_pretrained(name_or_path)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        try:
            self.normalize = bool(AutoFeatureExtractor.from_pretrained(name_or_path).do_normalize)
        except Exception:
            self.normalize = True
        self.layer = layer
        self.feat_dim = self.model.config.hidden_size

    def train(self, mode=True):      # always stays in eval mode (frozen, no dropout)
        return super().train(False)

    @torch.no_grad()
    def forward(self, wav):
        if self.normalize:           # same zero-mean / unit-variance as the HF feature extractor
            wav = (wav - wav.mean(dim=1, keepdim=True)) / torch.sqrt(wav.var(dim=1, keepdim=True) + 1e-7)
        out = self.model(wav, output_hidden_states=True)
        feats = out.hidden_states[self.layer]            # (B, frames, 768)
        return feats.transpose(1, 2).unsqueeze(1)        # (B, 1, 768, frames)


class SourceTracer(nn.Module):
    def __init__(self, model_type, num_classes, w2v2_path="facebook/wav2vec2-base", w2v2_layer=5,
                 head="softmax", emb_dim=0, aam_margin=AAM_MARGIN, aam_scale=AAM_SCALE):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        if model_type not in MODEL_TYPES:
            raise ValueError(f"model_type must be one of {MODEL_TYPES}")
        self.model_type = model_type
        if model_type == "refd":
            self.w2v2 = Wav2Vec2Frontend(w2v2_path, w2v2_layer)
            self.classifier = W2VAASIST(self.w2v2.feat_dim, num_classes)
        elif model_type == "win":
            self.w2v2 = None
            self.classifier = WINSourceTracer(num_classes)          # raw waveform, 64-dim fingerprint
        else:
            self.w2v2 = None
            self.classifier = build_aasist(num_classes)
        self.head = head
        hidden_dim = WINSourceTracer.hidden_dim if model_type == "win" else HIDDEN_DIM
        self.custom = attach_head(self.classifier, hidden_dim, num_classes, head, emb_dim,
                                  aam_margin, aam_scale)

    def frontend(self, wav):
        return self.w2v2(wav) if self.w2v2 is not None else wav

    def classify(self, inp, freq_aug=False, labels=None):
        """Returns (fingerprint, logits). With the AAM head, `labels` switch the margin on
        (training only); without labels the logits are scale * cosine (no margin)."""
        if self.model_type == "aasist":
            h, out = self.classifier(inp, Freq_aug=freq_aug)
        else:
            h, out = self.classifier(inp)
        if not self.custom:
            return h, out
        if hasattr(self.classifier, "st_bottleneck"):
            h = self.classifier.st_bottleneck(h)
        return h, self.head_logits(h, labels)

    def head_logits(self, emb, labels=None):
        """Logits from a fingerprint; re-used by mixup to apply the margin for 2 label sets."""
        if not self.custom:
            return self.classifier.out_layer(emb)
        if isinstance(self.classifier.st_head, AAMSoftmax):
            return self.classifier.st_head(emb, labels)
        return self.classifier.st_head(emb)

    @property
    def is_pair(self):
        return self.custom and isinstance(self.classifier.st_head, FFCosine)

    @property
    def fingerprint_dim(self):
        if hasattr(self.classifier, "st_bottleneck"):
            return self.classifier.st_bottleneck.out_features
        return WINSourceTracer.hidden_dim if self.model_type == "win" else HIDDEN_DIM

    def pair_logits(self, ha, hb):
        """FFCosine score w * cos + b of fingerprint pairs (pairwise head only)."""
        return self.classifier.st_head.pair_logits(ha, hb)

    def set_prototypes(self, hidden, labels):
        """Pairwise head: class prototypes = mean train fingerprint (used only for closed-set logits)."""
        if self.is_pair:
            self.classifier.st_head.set_prototypes(hidden, labels)

    @torch.no_grad()
    def logits_from_hidden(self, hidden):
        """Recompute logits for fingerprints already extracted (numpy in, numpy out)."""
        p = next(self.parameters())
        h = torch.as_tensor(hidden, dtype=torch.float32, device=p.device)
        return self.head_logits(h).float().cpu().numpy()

    def set_margin(self, margin):
        if self.custom and isinstance(self.classifier.st_head, AAMSoftmax):
            self.classifier.st_head.set_margin(margin)

    def forward(self, wav, freq_aug=False):
        return self.classify(self.frontend(wav), freq_aug)


def build_from_config(cfg, num_classes=None):
    """Rebuild the exact model a training run used (old config.json files work too)."""
    return SourceTracer(cfg["model_type"], num_classes or len(cfg["known_systems"]),
                        cfg.get("w2v2_path", "facebook/wav2vec2-base"), cfg.get("w2v2_layer", 5),
                        head=cfg.get("head", "softmax"), emb_dim=cfg.get("emb_dim", 0),
                        aam_margin=cfg.get("aam_margin", AAM_MARGIN),
                        aam_scale=cfg.get("aam_scale", AAM_SCALE))
