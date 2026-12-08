"""
Rival generators for MINING=rival, worked out from the system NAMES only (no metadata file).

Firc et al. (Interspeech 2026) mine two kinds of rivals:
  * structural rivals       : overlapping architectures (e.g. suno_bark vs suno_bark-small)
  * disentanglement rivals  : same speaker / voice, different generator
                              (e.g. tts_models_en_ljspeech_vits--neon vs ..._tacotron2-DDC)

Here:
  family(name) = architecture family from keywords in the name (vits, tacotron2, glow-tts, bark, xtts, ...)
  voice(name)  = training voice / corpus. For Coqui names "tts_models_<lang>_<corpus>[_<speaker>]_<model>"
                 it is "<lang>_<corpus>[_<speaker>]" (e.g. en_ljspeech, de_thorsten, it_mai_female).
                 Multi-speaker / zero-shot systems (xtts, bark, ...) get no voice (they have many).
Two different systems are rivals if they share a family OR a voice.

The map actually used is written to <EXP>/rival_map.txt -- check it once.
"""

import re

# order matters: first match wins (more specific keywords first)
FAMILY_RULES = [
    ("bark", r"bark"),
    ("xtts", r"xtts|vixtts"),                  # vixTTS is fine-tuned XTTS
    ("tacotron2", r"tacotron2|tacotron"),
    ("glow-tts", r"glow-tts|glow_tts|glowtts"),
    ("vits", r"vits|mms-tts"),                 # facebook MMS-TTS models are VITS
    ("fastpitch", r"fast_pitch|fastpitch|fast-pitch"),
    ("speedy-speech", r"speedy-speech|speedy_speech"),
    ("overflow", r"overflow"),
    ("capacitron", r"capacitron"),
    ("tortoise", r"tortoise"),
    ("parler", r"parler"),
    ("flow-matching", r"(^|[_-])(f5|e2)-tts|matcha"),
    ("speecht5", r"speecht5"),
    ("griffin-lim", r"griffin"),
]

MULTI_SPEAKER_CORPORA = {"multi-dataset", "multilingual", "vctk", "cv", "common-voice", "custom"}


def family(name):
    n = name.lower()
    for fam, pat in FAMILY_RULES:
        if re.search(pat, n):
            return fam
    return None


def voice(name):
    """'<lang>_<corpus>[_<speaker>]' for Coqui single-voice models, else None."""
    n = name.lower()
    m = re.match(r"tts_models_([a-z]{2,3}(?:-[a-z]+)?)_(.+)$", n)
    if not m:
        return None
    lang, rest = m.group(1), m.group(2)
    parts = rest.split("_")
    corpus = parts[0]
    if corpus in MULTI_SPEAKER_CORPORA:
        # common-voice models are one speaker set per language: same lang + cv = same voice data
        return f"{lang}_{corpus}" if corpus in ("cv", "common-voice") else None
    if corpus == "mai" and len(parts) > 2 and parts[1] in ("female", "male"):
        return f"{lang}_mai_{parts[1]}"
    return f"{lang}_{corpus}"


def rival_matrix(systems):
    """systems: list of class names (index = class id). Returns (C x C bool matrix, text report)."""
    C = len(systems)
    fam = [family(s) for s in systems]
    voc = [voice(s) for s in systems]
    R = [[False] * C for _ in range(C)]
    for i in range(C):
        for j in range(C):
            if i != j and ((fam[i] and fam[i] == fam[j]) or (voc[i] and voc[i] == voc[j])):
                R[i][j] = True
    lines = [f"{'system':50s} {'family':14s} {'voice':18s} rivals"]
    for i, s in enumerate(systems):
        riv = [systems[j] for j in range(C) if R[i][j]]
        lines.append(f"{s:50s} {str(fam[i]):14s} {str(voc[i]):18s} {', '.join(riv) if riv else '-'}")
    n_with = sum(any(r) for r in R)
    lines.append(f"\n{n_with} of {C} systems have at least one rival.")
    return R, "\n".join(lines)
