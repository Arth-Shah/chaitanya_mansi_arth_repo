"""
Reading the (already augmented) audio straight from split folders + metadata CSVs.

Each split = one audio folder + one CSV. The CSV needs two columns:
  * path column   (default "filename"): file path, relative to the split folder
                                        (absolute paths also work)
  * system column (default "model")   : name of the generating system = class label

Labels: systems present in the TRAIN csv are the known classes 0..N-1 (sorted by
name). Any other system in dev/eval/test is "unseen" (OOD) and gets label -1.
"""

import os
from math import gcd

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

OOD_LABEL = -1


def read_split_csv(csv_path, audio_dir, path_col="filename", system_col="model"):
    """Returns a DataFrame with columns 'path' (full path) and 'system'."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    for col in (path_col, system_col):
        if col not in df.columns:
            raise ValueError(f"{csv_path} has no column '{col}'. Columns found: {list(df.columns)}. "
                             f"Set PATH_COL / SYSTEM_COL in run.sh.")
    paths = [p if os.path.isabs(p) else os.path.join(audio_dir, p) for p in df[path_col].astype(str)]
    return pd.DataFrame({"path": paths, "system": df[system_col].astype(str).str.strip()})


def known_systems_from_train(train_df):
    return sorted(train_df["system"].unique().tolist())


def drop_missing(df, name):
    exists = df["path"].map(os.path.isfile)
    n_missing = int((~exists).sum())
    if n_missing:
        examples = df.loc[~exists, "path"].head(3).tolist()
        print(f"[WARN] {name}: {n_missing} of {len(df)} files listed in the CSV do not exist "
              f"and are skipped, e.g. {examples}")
    return df[exists].reset_index(drop=True), n_missing


def write_label_assignment(path, known, all_dfs):
    """Same format as the old scripts: name | id | ID/OOD."""
    unseen = sorted({s for df in all_dfs for s in df["system"]} - set(known))
    with open(path, "w") as f:
        for i, name in enumerate(known):
            f.write(f"{name.ljust(50)}|{str(i).ljust(3)}|ID\n")
        for j, name in enumerate(unseen):
            f.write(f"{name.ljust(50)}|{str(len(known) + j).ljust(3)}|OOD\n")


class CSVAudioDataset(Dataset):
    """Returns (waveform FloatTensor (num_samples,), label, index).
    label = class id for known systems, -1 for unseen systems."""

    def __init__(self, df, known_systems, num_samples=64600, sr=16000, train=False,
                 max_per_class=-1, seed=0):
        self.known = {name: i for i, name in enumerate(known_systems)}
        df = df.reset_index(drop=True)
        if max_per_class > 0:   # quick tests / smaller NSD reference set
            df = (df.sample(frac=1.0, random_state=seed)
                    .groupby("system", sort=False).head(max_per_class)
                    .sort_index().reset_index(drop=True))
        self.df = df
        self.paths = df["path"].tolist()
        self.systems = df["system"].tolist()
        self.labels = np.array([self.known.get(s, OOD_LABEL) for s in self.systems], dtype=np.int64)
        self.num_samples = num_samples
        self.sr = sr
        self.train = train

    def __len__(self):
        return len(self.paths)

    def _load(self, path):
        wav, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)                       # stereo -> mono
        if sr != self.sr:
            g = gcd(sr, self.sr)
            wav = resample_poly(wav, self.sr // g, sr // g).astype(np.float32)
        return wav

    def _fix_length(self, wav):
        n = self.num_samples
        if len(wav) == 0:
            return np.zeros(n, dtype=np.float32)
        if len(wav) >= n:
            # random window while training, first window for dev/eval (reproducible)
            offset = np.random.randint(0, len(wav) - n + 1) if self.train else 0
            return wav[offset:offset + n]
        return np.pad(wav, (0, n - len(wav)), mode="wrap")

    def __getitem__(self, idx):
        wav = self._fix_length(self._load(self.paths[idx]))
        return torch.from_numpy(np.ascontiguousarray(wav)), int(self.labels[idx]), idx


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random
    random.seed(seed)
