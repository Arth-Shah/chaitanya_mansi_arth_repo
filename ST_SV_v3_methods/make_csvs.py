"""
Build new metadata CSVs for the augmented audio written by preprocess_raw_audio.py.

Augmented files are named  <clipidx>_<classid>_<augtype>_<original stem>.<ext>
e.g.  011099_22_speech_fake_0011100.wav   (from fake_0011100.flac in the original CSV)

For every file found in <raw_root>/<split>/ this script looks up the original clip
(by its file name stem) in the ORIGINAL metadata CSV of that split and writes

  <out_dir>/<split>_metadata.csv   with columns
    filename        new file name, relative to <raw_root>/<split>/
    model           source system (label), copied from the original CSV
    augmentation    original | reverb | speech | music | noise
    source_filename file name in the original CSV
    ...             all other original columns (language, duration_sec, ...)

Usage (on the cluster, only pandas needed):
  python make_csvs.py --raw_root /home/s202521004/data/raw_audio \
      --train_csv /home/s202521004/data/train_metadata.csv \
      --dev_csv   /home/s202521004/data/dev_metadata.csv \
      --eval_csv  /home/s202521004/data/test_metadata.csv
"""

import argparse
import os
import re
import sys

import pandas as pd

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")
NAME_RE = re.compile(r"^(\d+)_(\d+)_(original|reverb|speech|music|noise)_(.+)$")


def build(split, raw_dir, orig_csv, out_csv, path_col, system_col):
    if not os.path.isdir(raw_dir):
        print(f"[SKIP] {split}: folder {raw_dir} not found")
        return
    orig = pd.read_csv(orig_csv)
    for col in (path_col, system_col):
        if col not in orig.columns:
            sys.exit(f"{orig_csv} has no column '{col}'. Columns: {list(orig.columns)}")
    stems = orig[path_col].astype(str).map(lambda p: os.path.splitext(os.path.basename(p))[0])
    if stems.duplicated().any():
        print(f"[WARN] {split}: {stems.duplicated().sum()} duplicate file names in {orig_csv}; "
              f"the first one is used")
    orig = orig.assign(_stem=stems).drop_duplicates("_stem").set_index("_stem")

    rows, bad_name, no_match = [], [], []
    for name in sorted(os.listdir(raw_dir)):
        base, ext = os.path.splitext(name)
        if ext.lower() not in AUDIO_EXT:
            continue                                   # skips .part leftovers, txt, ...
        m = NAME_RE.match(base)
        if not m:
            bad_name.append(name)
            continue
        clip_idx, class_id, aug, stem = m.groups()
        if stem not in orig.index:
            no_match.append(name)
            continue
        src = orig.loc[stem]
        row = {"filename": name, "model": src[system_col], "augmentation": aug,
               "source_filename": src[path_col], "clip_index": int(clip_idx), "class_id": int(class_id)}
        for col, val in src.items():
            if col not in (path_col, system_col) and col not in row:
                row[col] = val
        rows.append(row)

    if not rows:
        print(f"[ERROR] {split}: no matching audio files in {raw_dir}")
        return
    df = pd.DataFrame(rows)
    # sanity check: one class id per system
    clash = df.groupby("model")["class_id"].nunique()
    if (clash > 1).any():
        print(f"[WARN] {split}: some systems have several class ids: {clash[clash > 1].to_dict()}")
    df.to_csv(out_csv, index=False)

    missing_clips = len(orig) - df["source_filename"].nunique()
    print(f"[OK] {split}: {len(df)} files, {df['model'].nunique()} systems, "
          f"augmentations {df['augmentation'].value_counts().to_dict()} -> {out_csv}")
    if missing_clips:
        print(f"     note: {missing_clips} clips of the original CSV have no file in {raw_dir}")
    if bad_name:
        print(f"[WARN] {split}: {len(bad_name)} files with an unexpected name skipped, e.g. {bad_name[:3]}")
    if no_match:
        print(f"[WARN] {split}: {len(no_match)} files not found in {orig_csv} skipped, e.g. {no_match[:3]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_root", required=True, help="Folder with train/ dev/ eval/ augmented audio")
    p.add_argument("--train_csv", required=True, help="ORIGINAL train metadata CSV")
    p.add_argument("--dev_csv", required=True, help="ORIGINAL dev metadata CSV")
    p.add_argument("--eval_csv", required=True, help="ORIGINAL eval/test metadata CSV")
    p.add_argument("--out_dir", default=None, help="Default: --raw_root")
    p.add_argument("--path_col", default="filename")
    p.add_argument("--system_col", default="model")
    a = p.parse_args()
    out_dir = a.out_dir or a.raw_root
    os.makedirs(out_dir, exist_ok=True)
    for split, csv in (("train", a.train_csv), ("dev", a.dev_csv), ("eval", a.eval_csv)):
        build(split, os.path.join(a.raw_root, split), csv,
              os.path.join(out_dir, f"{split}_metadata.csv"), a.path_col, a.system_col)


if __name__ == "__main__":
    main()
