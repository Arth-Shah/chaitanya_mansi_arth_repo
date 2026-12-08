"""
Save the fingerprints (AASIST / WIN / REFD, any objective) for train / dev / eval, so they can be clustered with DBSCAN.
The fingerprint is the vector just before the 24-way head: the 160-dim "last_hidden",
or the bottleneck output if the run used --emb_dim.

Nothing is retrained. It loads a checkpoint written by train.py and runs it once.

For every split it writes  <out_folder>/embeddings/<tag>/
    <split>.npz       emb (N,dim) float32, logits (N,24), labels (N,) [-1 = unseen system],
                      ood_score (N,) [high = unseen], flagged (N,) [detector says unseen]
                      (detector = OOD_METHOD env / --ood_method, else the one the run trained with,
                       else knn; any objective incl. pairwise works -- same file format as before)
    <split>_meta.csv  one row per clip, same order: path, system, + every extra column
                      of your metadata CSV (augmentation, language, speaker, ...)
    info.json         checkpoint, known systems, detector + threshold (from dev EER)

Usage (from the ST_SV folder, on a GPU node):
    python extract_embeddings.py --out_folder exp/aasist_best_ood \
        --train_dir ... --train_csv ... --dev_dir ... --dev_csv ... --eval_dir ... --eval_csv ...
    # another checkpoint, e.g. the last epoch:
    python extract_embeddings.py ... --model_path exp/aasist_best_ood/checkpoint/epoch_30.pth --tag epoch30
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from stlib.data import CSVAudioDataset, drop_missing, read_split_csv
from stlib.engine import extract, make_loader
from stlib.models import build_from_config
from stlib.ood import OOD_METHODS, compute_metrics, make_detector


def parse_args():
    p = argparse.ArgumentParser("Extract AASIST embeddings for clustering")
    p.add_argument("--out_folder", required=True, help="Folder written by train.py (has config.json)")
    p.add_argument("--model_path", default=None, help="Default: <out_folder>/best_model.pth")
    p.add_argument("--tag", default=None, help="Sub-folder name. Default: checkpoint file name")
    for s in ("train", "dev", "eval", "test"):
        p.add_argument(f"--{s}_dir", default="")
        p.add_argument(f"--{s}_csv", default="")
    p.add_argument("--train_per_class", type=int, default=300,
                   help="Train clips per known system to save (used to fit PCA/LDA and the detector). -1 = all")
    p.add_argument("--ood_method", choices=OOD_METHODS, default=os.environ.get("OOD_METHOD") or None,
                   help="detector for the 'flagged' subset (default: OOD_METHOD env, else the run's; older runs: nsd)")
    p.add_argument("--knn_k", type=int, default=int(os.environ["KNN_K"]) if os.environ.get("KNN_K") else None)
    p.add_argument("--max_per_class", type=int, default=-1,
                   help="Clips per system for dev/eval/test (-1 = all). Use e.g. 300 to cap big systems")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def extra_columns(csv_path, audio_dir, path_col, system_col):
    """All metadata columns of the CSV, keyed by the same full path read_split_csv builds."""
    raw = pd.read_csv(csv_path)
    raw["path"] = [p if os.path.isabs(p) else os.path.join(audio_dir, p) for p in raw[path_col].astype(str)]
    raw = raw.drop(columns=[c for c in (path_col, system_col) if c in raw.columns])
    return raw.drop_duplicates("path")


def main(a):
    with open(os.path.join(a.out_folder, "config.json")) as f:
        cfg = json.load(f)
    known = cfg["known_systems"]
    model_path = a.model_path or os.path.join(a.out_folder, "best_model.pth")
    tag = a.tag or os.path.splitext(os.path.basename(model_path))[0]
    out_dir = os.path.join(a.out_folder, "embeddings", tag)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    bs = a.batch_size or cfg["eval_batch_size"]

    model = build_from_config(cfg).to(device)
    sd = torch.load(model_path, map_location=device)
    model.classifier.load_state_dict(sd["classifier"] if "classifier" in sd else sd)  # last.pth also works
    model.eval()
    print(f"[INFO] {cfg['model_type']} {model_path} -> {out_dir} | device {device}")

    path_col, system_col = cfg["path_col"], cfg["system_col"]
    outs = {}
    for split in ("train", "dev", "eval", "test"):
        d, c = getattr(a, f"{split}_dir"), getattr(a, f"{split}_csv")
        if not c:
            continue
        df, _ = drop_missing(read_split_csv(c, d, path_col, system_col), split)
        if split == "train":
            df = df[df["system"].isin(known)]
        cap = a.train_per_class if split == "train" else a.max_per_class
        ds = CSVAudioDataset(df, known, cfg["num_samples"], max_per_class=cap, seed=cfg["seed"])
        o = extract(model, make_loader(ds, bs, a.num_workers), device, desc=split)
        meta = ds.df.iloc[o["index"]].reset_index(drop=True)
        meta = meta.merge(extra_columns(c, d, path_col, system_col), on="path", how="left")
        o["meta"] = meta
        outs[split] = o
        print(f"[INFO] {split}: {len(meta)} clips, {meta['system'].nunique()} systems")

    # known/unseen flag, threshold at the dev EER point (same recipe as evaluate.py)
    ood_method = a.ood_method or cfg.get("ood_method", "nsd")   # runs trained before this version used NSD
    knn_k = a.knn_k or cfg.get("knn_k", 5)
    threshold = float("nan")
    if "train" in outs:
        nsd = make_detector(ood_method, knn_k).fit(outs["train"]["hidden"], outs["train"]["logits"])
        for o in outs.values():
            o["ood_score"] = nsd.ood_score(o["hidden"], o["logits"])
        if "dev" in outs:
            m = compute_metrics(outs["dev"]["labels"], outs["dev"]["logits"], outs["dev"]["ood_score"])
            threshold = m["threshold"]
            print(f"[INFO] {ood_method} dev EER {m['ood_eer']:.2f}% -> threshold {threshold:.6g}")
    for split, o in outs.items():
        score = o.get("ood_score", np.full(len(o["labels"]), np.nan))
        flagged = score >= threshold if np.isfinite(threshold) else np.zeros(len(score), bool)
        np.savez_compressed(os.path.join(out_dir, f"{split}.npz"),
                            emb=o["hidden"].astype(np.float32), logits=o["logits"].astype(np.float32),
                            labels=o["labels"], ood_score=score, flagged=flagged)
        o["meta"].to_csv(os.path.join(out_dir, f"{split}_meta.csv"), index=False)

    with open(os.path.join(out_dir, "info.json"), "w") as f:
        json.dump({"model_path": model_path, "model_type": cfg["model_type"], "head": cfg.get("head", "softmax"),
                   "emb_dim": cfg.get("emb_dim", 0), "known_systems": known,
                   "ood_method": ood_method, "ood_threshold": threshold, "nsd_threshold": threshold, "train_per_class": a.train_per_class,
                   "splits": {s: len(o["labels"]) for s, o in outs.items()}}, f, indent=2)
    print(f"[DONE] embeddings in {out_dir}")


if __name__ == "__main__":
    main(parse_args())
