"""
Tiny FAKE dataset for testing the whole pipeline on CPU (no real audio needed).
Each "generator" = noise through its own random filter + its own tone, so it is learnable.

    python tests/make_fake_data.py /tmp/fake      # writes train/ dev/ eval/ + *_metadata.csv
"""
import os
import zlib
import sys

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import lfilter

KNOWN = ["suno_bark", "suno_bark-small", "tts_models_en_ljspeech_vits--neon",
         "tts_models_en_ljspeech_tacotron2-DDC", "tts_models_it_mai_female_glow-tts",
         "tts_models_it_mai_female_vits"]
DEV_UNSEEN = ["tts_models_de_thorsten_vits", "MeloTTS", "f5-tts"]
EVAL_UNSEEN = ["tts_models_en_ljspeech_glow-tts", "e2-tts", "parler_tts_mini_v1", "OpenVoiceV2"]
LANG = {"it": "it", "de": "de"}


def clip(system, rng, sr):
    srng = np.random.default_rng(zlib.crc32(system.encode()))
    b = srng.normal(size=8)
    f0 = srng.uniform(100, 3000)
    n = int(sr * rng.uniform(3.0, 6.0))
    t = np.arange(n) / sr
    x = lfilter(b, [1.0], rng.normal(size=n)) * 0.05 + 0.1 * np.sin(2 * np.pi * f0 * t)
    return (x / (np.abs(x).max() + 1e-9) * 0.5).astype(np.float32)


def main(root):
    rng = np.random.default_rng(0)
    plan = {"train": (KNOWN, 20), "dev": (KNOWN[:3] + DEV_UNSEEN, 16), "eval": (KNOWN[2:] + EVAL_UNSEEN, 30)}
    for split, (systems, n) in plan.items():
        os.makedirs(os.path.join(root, split), exist_ok=True)
        rows = []
        for s in systems:
            for i in range(n):
                sr = 22050 if i % 5 == 0 else 16000          # some clips need resampling
                fn = f"{s}_{i:03d}.flac"
                sf.write(os.path.join(root, split, fn), clip(s, rng, sr), sr)
                lang = "it" if "_it_" in s else "de" if "_de_" in s else "en"
                rows.append({"filename": fn, "model": s, "language": lang})
        pd.DataFrame(rows).to_csv(os.path.join(root, f"{split}_metadata.csv"), index=False)
        print(f"{split}: {len(rows)} clips, {len(systems)} systems")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake")
