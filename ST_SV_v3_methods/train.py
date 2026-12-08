"""
Train a source-tracing model (AASIST, WIN or REFD) on already-augmented audio.

Objectives (--head, set by OBJECTIVE in run.sh):
  softmax : global anchoring, softmax cross-entropy over the known generators (OBJECTIVE=ce)
  aam     : global anchoring + additive angular margin (OBJECTIVE=aam, default)
  pair    : pairwise verification, FFCosine score + BCE on same/different generator pairs,
            pairs chosen by --mining random | hard | directional | rival (OBJECTIVE=pair)
For every objective the FINGERPRINT (backbone output, or the bottleneck output if --emb_dim > 0)
is what verification, the unseen detector and DBSCAN / HDBSCAN use.

After every epoch:
  1. fingerprints + logits for a reference sample of TRAIN clips (--nsd_train_per_class per system)
     (pair: class prototypes are refreshed from them, giving the closed-set logits)
  2. fingerprints + logits for ALL dev clips (known + unseen systems)
  3. unseen detector (--ood_method, default knn) fitted on 1, threshold at the dev EER point
       -> ood_acc, ood_eer, ood_auroc, known_acc, open_set_acc, val_loss
  4. sv_eer / sv_tpr01 = cosine verification on dev fingerprints (stlib/sv.py)
  5. hdb_ari = HDBSCAN on the dev fingerprints (known + unseen systems), small settings grid,
     best ARI kept (every --cluster_every epochs). Gradients cannot flow through HDBSCAN, so it
     does NOT change the weights: it decides WHICH epoch's weights are kept.
  6. if the --select_metric (default hdb_ari) beats the best so far -> save best_model.pth
Paths are normally passed by run.sh; see MANUAL.md.
"""

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from stlib.data import (CSVAudioDataset, drop_missing, known_systems_from_train,
                        read_split_csv, seed_worker, write_label_assignment)
from stlib.engine import TQDM_KW, extract, make_loader
from stlib.heads import AAM_MARGIN, AAM_SCALE
from stlib.models import HEADS, MODEL_TYPES, SourceTracer, build_from_config
from stlib.ood import OOD_METHODS, compute_metrics, make_detector
from stlib.pairs import MININGS, PKBatchSampler, class_prototypes, kmeans_groups, mine_pairs
from stlib.rivals import rival_matrix
from stlib.sv import sv_metrics
from cluster_dbscan import Projector, cluster_metrics, run_hdbscan

# metric name -> True if higher is better
SELECT_METRICS = {"hdb_ari": True, "sv_eer": False, "sv_tpr01": True, "ood_acc": True, "open_set_acc": True,
                  "ood_auroc": True, "ood_eer": False, "known_acc": True, "val_loss": False}

DEFAULTS = {  # per model type, used when the flag is not given
    "refd":   {"batch_size": 32, "lr": 5e-4, "weight_decay": 5e-4, "freq_aug": False},
    "aasist": {"batch_size": 12, "lr": 1e-4, "weight_decay": 1e-4, "freq_aug": True},
    "win":    {"batch_size": 32, "lr": 1e-4, "weight_decay": 1e-4, "freq_aug": False},
}


def parse_args():
    p = argparse.ArgumentParser("Source tracing training (best OOD dev accuracy)")
    p.add_argument("--model_type", choices=MODEL_TYPES, default="refd")

    # classifier head (ST_SV)
    p.add_argument("--head", choices=HEADS, default="aam", help="aam = additive angular margin softmax")
    p.add_argument("--mining", choices=MININGS, default="random",
                   help="pairwise only (--head pair): how non-target pairs are chosen")
    p.add_argument("--teacher", default="",
                   help="pairwise only: checkpoint of a trained run whose fingerprints rank pairs "
                        "(hard / directional mining). Empty = the model being trained")
    p.add_argument("--pair_k", type=int, default=4, help="pairwise only: clips per generator in a batch")
    p.add_argument("--ood_method", choices=OOD_METHODS, default="knn",
                   help="unseen detector for the per-epoch dev check (and later evaluate / extract)")
    p.add_argument("--knn_k", type=int, default=5)
    p.add_argument("--emb_dim", type=int, default=0, help="Bottleneck size before the head (0 = none, 160-dim)")
    p.add_argument("--aam_margin", type=float, default=AAM_MARGIN)
    p.add_argument("--aam_scale", type=float, default=AAM_SCALE)
    p.add_argument("--aam_warmup", type=int, default=3,
                   help="Epochs over which the margin grows linearly from 0 to --aam_margin")

    # data
    p.add_argument("--train_dir", required=True)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--dev_dir", required=True)
    p.add_argument("--dev_csv", required=True)
    p.add_argument("--path_col", default="filename", help="CSV column with the audio file name/path")
    p.add_argument("--system_col", default="model", help="CSV column with the source system (label)")
    p.add_argument("--num_samples", type=int, default=64600, help="Samples per clip at 16 kHz (~4 s)")
    p.add_argument("--out_folder", default="exp/run1")

    # wav2vec2 (refd only)
    p.add_argument("--w2v2_path", default="facebook/wav2vec2-base",
                   help="HuggingFace name or a local folder with the downloaded model")
    p.add_argument("--w2v2_layer", type=int, default=5)

    # training
    p.add_argument("--num_epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=None, help="Clips per step (mixup doubles it)")
    p.add_argument("--eval_batch_size", type=int, default=None, help="Default: 2 x batch_size")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--lr_decay", type=float, default=0.5, help="Multiply LR by this ...")
    p.add_argument("--interval", type=int, default=10, help="... every this many epochs")
    p.add_argument("--mixup", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--freq_aug", action=argparse.BooleanOptionalAction, default=None,
                   help="AASIST sinc-filter masking (aasist only)")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=688)

    # model selection
    p.add_argument("--select_metric", choices=list(SELECT_METRICS), default="hdb_ari")
    p.add_argument("--cluster_every", type=int, default=1,
                   help="Run HDBSCAN on dev every N epochs (0 = never; needed for --select_metric hdb_ari)")
    p.add_argument("--cluster_per_class", type=int, default=200, help="Dev clips per system used for HDBSCAN")
    p.add_argument("--cluster_project", default="none,lda", help="Fingerprint projections tried (none,pca,lda)")
    p.add_argument("--cluster_selection", default="eom,leaf", help="HDBSCAN selection methods tried")
    p.add_argument("--cluster_mcs", default="10,25", help="HDBSCAN min_cluster_size values tried")
    p.add_argument("--cluster_ms", default="5,10", help="HDBSCAN min_samples values tried")
    p.add_argument("--nsd_train_per_class", type=int, default=200,
                   help="Train clips per known system in the per-epoch reference set (detector, prototypes) (-1 = all)")
    p.add_argument("--max_per_class", type=int, default=-1, help="Quick test: clips per system per split")

    p.add_argument("--resume", action="store_true", help="Continue from <out_folder>/last.pth")
    p.add_argument("--check_only", action="store_true", help="Only check CSVs / files and exit")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    for k, v in DEFAULTS[args.model_type].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.eval_batch_size is None:
        args.eval_batch_size = 2 * args.batch_size
    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def mixup(x, y, alpha=0.5):
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[perm], y, y[perm], lam


def load_data(args):
    train_df = read_split_csv(args.train_csv, args.train_dir, args.path_col, args.system_col)
    dev_df = read_split_csv(args.dev_csv, args.dev_dir, args.path_col, args.system_col)
    train_df, _ = drop_missing(train_df, "train")
    dev_df, _ = drop_missing(dev_df, "dev")
    known = known_systems_from_train(train_df)

    dev_unseen = sorted(set(dev_df["system"]) - set(known))
    print(f"[INFO] train: {len(train_df)} clips, {len(known)} known systems")
    print(f"[INFO] dev  : {len(dev_df)} clips, {dev_df['system'].nunique()} systems "
          f"({dev_df['system'].nunique() - len(dev_unseen)} known, {len(dev_unseen)} unseen)")
    return train_df, dev_df, known


def train_one_epoch(model, loader, optimizer, criterion, args, epoch):
    model.train()
    total, correct, seen = 0.0, 0, 0
    bar = tqdm(loader, desc=f"Epoch [{epoch}/{args.num_epochs}]", **TQDM_KW)
    for wav, y, _ in bar:
        wav, y = wav.to(args.device, non_blocking=True), y.to(args.device)
        inp = model.frontend(wav)                       # wav2vec2 features or raw audio
        n = y.size(0)
        if args.mixup:
            mixed, ya, yb, lam = mixup(inp, y)
            emb, logits = model.classify(torch.cat([inp, mixed]), args.freq_aug)  # no margin
            ta, tb = torch.cat([y, ya]), torch.cat([y, yb])
            # AAM: the margin depends on the target, so build logits once per label set
            la, lb = model.head_logits(emb, ta), model.head_logits(emb, tb)
            loss = lam * criterion(la, ta) + (1 - lam) * criterion(lb, tb)
        else:
            _, logits = model.classify(inp, args.freq_aug, labels=y)
            loss = criterion(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        correct += (logits[:n].argmax(1) == y).sum().item()
        seen += n
        total += loss.item() * n
        bar.set_postfix(loss=f"{total / seen:.4f}", acc=f"{100 * correct / seen:.2f}")
    return total / seen, 100 * correct / seen


def train_one_epoch_pair(model, loader, optimizer, args, epoch, teacher_emb=None, rival=None, rng=None):
    """Pairwise verification (Siamese): FFCosine score w*cos(h_a, h_b)+b, BCE on same/different
    generator. Pairs are built inside each P x K batch by mine_pairs (MINING). No mixup."""
    model.train()
    bce = nn.BCEWithLogitsLoss()
    total, correct, seen, n_riv = 0.0, 0, 0, 0
    bar = tqdm(loader, desc=f"Epoch [{epoch}/{args.num_epochs}] pair-{args.mining}", **TQDM_KW)
    for wav, y, idx in bar:
        wav, y = wav.to(args.device, non_blocking=True), y.to(args.device)
        emb, _ = model.classify(model.frontend(wav), args.freq_aug)
        h_mine = (torch.as_tensor(teacher_emb[idx.numpy()], device=emb.device)
                  if teacher_emb is not None else emb.detach())
        mined = mine_pairs(h_mine, y, args.mining, rival, rng)
        if mined is None:
            continue
        a, b, t, nr = (x.to(args.device) if torch.is_tensor(x) else x for x in mined)
        logits = model.pair_logits(emb[a], emb[b])
        loss = bce(logits, t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        correct += ((logits > 0).float() == t).sum().item()
        seen += len(t)
        n_riv += nr
        total += loss.item() * len(t)
        bar.set_postfix(loss=f"{total / seen:.4f}", pair_acc=f"{100 * correct / seen:.2f}")
    if args.mining == "rival":
        print(f"[INFO] rival pairs used this epoch: {n_riv}", flush=True)
    return total / max(seen, 1), 100 * correct / max(seen, 1)


def teacher_fingerprints(path, train_set, args):
    """Fingerprints of a trained TEACHER run for every train clip (first 4 s, no augmentation)."""
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")
    with open(cfg_path) as f:
        tcfg = json.load(f)
    teacher = build_from_config(tcfg).to(args.device)
    sd = torch.load(path, map_location=args.device)
    teacher.classifier.load_state_dict(sd["classifier"] if "classifier" in sd else sd)
    ds = CSVAudioDataset(train_set.df, tcfg["known_systems"], args.num_samples)
    out = extract(teacher, make_loader(ds, args.eval_batch_size, args.num_workers), args.device,
                  desc="Teacher fingerprints (train)")
    emb = np.zeros((len(ds), out["hidden"].shape[1]), np.float32)
    emb[out["index"]] = out["hidden"]
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[INFO] teacher {path} ({tcfg['model_type']}, {tcfg.get('head', 'softmax')}): "
          f"{len(emb)} train fingerprints, dim {emb.shape[1]}")
    return emb


def update_sampler(sampler, hidden, labels, n_classes, seed):
    """hard: class similarity, directional: k-means groups -- from class prototypes."""
    if sampler is None:
        return
    protos = class_prototypes(hidden, labels, n_classes)
    if sampler.mode == "hard":
        sampler.set_class_similarity(protos @ protos.T)
    elif sampler.mode == "directional":
        sampler.set_groups(kmeans_groups(protos, sampler.P, seed))


def dev_clustering(dev_h, dev_sys, bank_h, bank_sys, args):
    """HDBSCAN on dev fingerprints with a small grid; returns the best setting's scores (by ARI).
    Same recipe as cluster_dbscan.py: centre + projection fitted on TRAIN, then unit length."""
    rng = np.random.default_rng(args.seed)
    keep = np.zeros(len(dev_sys), bool)
    for s in np.unique(dev_sys):
        idx = np.flatnonzero(dev_sys == s)
        keep[rng.permutation(idx)[:args.cluster_per_class]] = True
    h, ys = dev_h[keep].astype(np.float64), dev_sys[keep]
    best = None
    for kind in args.cluster_project.split(","):
        Z = Projector(kind, 32).fit(bank_h.astype(np.float64), bank_sys)(h)
        for sel in args.cluster_selection.split(","):
            for mcs in (int(x) for x in args.cluster_mcs.split(",")):
                for ms in (int(x) for x in args.cluster_ms.split(",")):
                    c = cluster_metrics(ys, run_hdbscan(Z, mcs, ms, sel))
                    if best is None or c["ari"] > best["hdb_ari"]:
                        best = {"hdb_ari": c["ari"], "hdb_ami": c["ami"], "hdb_noise": c["noise_frac"],
                                "hdb_purity": c["purity_clustered_only"], "hdb_clusters": c["n_clusters"],
                                "hdb_setting": f"{kind}/{sel}/mcs{mcs}/ms{ms}"}
    return best


def is_better(value, best, higher):
    if value is None or math.isnan(value):
        return False
    if best is None:
        return True
    return value > best if higher else value < best


def main(args):
    set_seed(args.seed)
    train_df, dev_df, known = load_data(args)
    if args.check_only:
        print("[CHECK] OK")
        return

    os.makedirs(os.path.join(args.out_folder, "checkpoint"), exist_ok=True)
    write_label_assignment(os.path.join(args.out_folder, "label_assignment.txt"), known, [dev_df])
    config = {k: v for k, v in vars(args).items() if k != "device"}
    config.update(num_classes=len(known), known_systems=known)
    with open(os.path.join(args.out_folder, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    select, higher = args.select_metric, SELECT_METRICS[args.select_metric]
    if select in ("ood_acc", "open_set_acc", "ood_auroc", "ood_eer") and set(dev_df["system"]) <= set(known):
        print(f"[WARN] dev has no unseen systems, so '{select}' cannot be computed. Using known_acc.")
        select, higher = "known_acc", True

    is_pair = args.head == "pair"
    if is_pair and args.mixup:
        print("[INFO] pairwise objective: mixup switched off (a mixed clip has no single source)")
        args.mixup = False
    train_set = CSVAudioDataset(train_df, known, args.num_samples, train=True,
                                max_per_class=args.max_per_class, seed=args.seed)
    dev_set = CSVAudioDataset(dev_df, known, args.num_samples, max_per_class=args.max_per_class,
                              seed=args.seed)
    bank_set = CSVAudioDataset(train_set.df, known, args.num_samples,  # no random crop
                               max_per_class=args.nsd_train_per_class, seed=args.seed)
    sampler, rival, teacher_emb = None, None, None
    if is_pair:
        rival, report = rival_matrix(known)
        rival = np.asarray(rival, bool)
        with open(os.path.join(args.out_folder, "rival_map.txt"), "w") as f:
            f.write(report + "\n")
        P = max(2, args.batch_size // args.pair_k)
        sampler = PKBatchSampler(train_set.labels, P, args.pair_k, args.mining, rival=rival, seed=args.seed,
                                 n_batches=max(1, len(train_set) // args.batch_size))
        train_loader = torch.utils.data.DataLoader(
            train_set, batch_sampler=sampler, num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker)
        print(f"[INFO] pairwise: {sampler.P} generators x {sampler.K} clips per batch, mining {args.mining}, "
              f"{len(sampler)} batches/epoch | rival map -> {args.out_folder}/rival_map.txt")
    else:
        train_loader = make_loader(train_set, args.batch_size, args.num_workers, shuffle=True,
                                   drop_last=len(train_set) > args.batch_size, seed=args.seed)
    dev_loader = make_loader(dev_set, args.eval_batch_size, args.num_workers)
    bank_loader = make_loader(bank_set, args.eval_batch_size, args.num_workers)
    print(f"[INFO] reference set (detector, prototypes, centring): {len(bank_set)} train clips | dev: {len(dev_set)} clips")

    model = SourceTracer(args.model_type, len(known), args.w2v2_path, args.w2v2_layer, head=args.head,
                         emb_dim=args.emb_dim, aam_margin=args.aam_margin,
                         aam_scale=args.aam_scale).to(args.device)
    n_params = sum(p.numel() for p in model.classifier.parameters())
    print(f"[INFO] {args.model_type} classifier: {n_params:,} trainable parameters | device {args.device}")
    print(f"[INFO] head {args.head}" + (f" (margin {args.aam_margin}, scale {args.aam_scale}, "
          f"warm-up {args.aam_warmup} epochs)" if args.head == "aam" else "")
          + (f" (mining {args.mining})" if is_pair else "")
          + f" | fingerprint dim {model.fingerprint_dim} | unseen detector {args.ood_method}")
    print(f"[INFO] batch_size {args.batch_size}" + (" (x2 with mixup)" if args.mixup else " (no mixup)")
          + f", eval_batch_size {args.eval_batch_size}, "
          f"lr {args.lr}, selecting on {select}")

    if is_pair and args.teacher:
        teacher_emb = teacher_fingerprints(args.teacher, train_set, args)
        update_sampler(sampler, teacher_emb, train_set.labels, len(known), args.seed)
    elif is_pair and args.mining in ("hard", "directional"):
        print(f"[INFO] no --teacher: {args.mining} mining ranks pairs with the model being trained "
              f"(batch class choice is uniform in epoch 1, then follows the previous epoch)")
    pair_rng = np.random.default_rng(args.seed)

    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=args.lr, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    start_epoch, best, best_epoch = 0, None, None
    last_path = os.path.join(args.out_folder, "last.pth")
    best_path = os.path.join(args.out_folder, "best_model.pth")
    history_path = os.path.join(args.out_folder, "history.csv")
    if args.resume and os.path.isfile(last_path):
        state = torch.load(last_path, map_location=args.device, weights_only=False)
        model.classifier.load_state_dict(state["classifier"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]
        print(f"[INFO] Resumed after epoch {start_epoch} (best {select} = {best} at epoch {best_epoch})")
    elif args.resume:
        print(f"[WARN] --resume given but {last_path} not found: starting from scratch")

    fields = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "known_acc", "ood_eer",
              "ood_auroc", "ood_acc", "open_set_acc", "threshold", "sv_eer", "sv_tpr1", "sv_tpr01",
              "hdb_ari", "hdb_ami", "hdb_noise", "hdb_purity", "hdb_clusters", "hdb_setting",
              "margin", "minutes", "saved_best"]
    if not (args.resume and os.path.isfile(history_path)):
        with open(history_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    for epoch in range(start_epoch, args.num_epochs):
        t0 = time.time()
        lr = args.lr * (args.lr_decay ** (epoch // args.interval))
        for g in optimizer.param_groups:
            g["lr"] = lr
        margin = args.aam_margin * min(1.0, (epoch + 1) / max(args.aam_warmup, 1))
        if args.head != "aam":
            margin = 0.0          # only the AAM head has a margin
        model.set_margin(margin)
        if is_pair:
            train_loss, train_acc = train_one_epoch_pair(model, train_loader, optimizer, args, epoch + 1,
                                                         teacher_emb, rival, pair_rng)
        else:
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, args, epoch + 1)

        # ---- OOD-aware dev evaluation
        bank = extract(model, bank_loader, args.device, desc="Reference (train)")
        if is_pair:   # class prototypes for the closed-set logits, then refresh the reference logits
            model.set_prototypes(bank["hidden"], bank["labels"])
            bank["logits"] = model.logits_from_hidden(bank["hidden"])
            if teacher_emb is None:
                update_sampler(sampler, bank["hidden"], bank["labels"], len(known), args.seed + epoch)
        det = make_detector(args.ood_method, args.knn_k).fit(bank["hidden"], bank["logits"])
        dev = extract(model, dev_loader, args.device, desc=f"Dev {epoch + 1}")
        m = compute_metrics(dev["labels"], dev["logits"], det.ood_score(dev["hidden"], dev["logits"]))
        dev_systems = np.asarray(dev_set.systems)[dev["index"]]
        m.update(sv_metrics(dev["hidden"], dev_systems, center=bank["hidden"].mean(0), seed=args.seed))
        m.update({"hdb_ari": float("nan"), "hdb_ami": float("nan"), "hdb_noise": float("nan"),
                  "hdb_purity": float("nan"), "hdb_clusters": "", "hdb_setting": ""})
        if args.cluster_every > 0 and (epoch + 1) % args.cluster_every == 0:
            tc = time.time()
            bank_systems = np.asarray(bank_set.systems)[bank["index"]]
            m.update(dev_clustering(dev["hidden"], dev_systems, bank["hidden"], bank_systems, args))
            print(f"[INFO] dev HDBSCAN: ARI {m['hdb_ari']:.3f} | noise {m['hdb_noise']:.2f} | purity "
                  f"{m['hdb_purity']:.2f} | {m['hdb_clusters']} clusters | {m['hdb_setting']} | "
                  f"{(time.time() - tc) / 60:.1f} min", flush=True)

        saved = is_better(m[select], best, higher)
        if saved:
            best, best_epoch = m[select], epoch + 1
            torch.save(model.classifier.state_dict(), best_path)
            with open(os.path.join(args.out_folder, "best_info.json"), "w") as f:
                json.dump({"epoch": best_epoch, "select_metric": select, **m}, f, indent=2)

        minutes = (time.time() - t0) / 60
        print(f"Epoch {epoch + 1}: lr {lr:.2e} | train loss {train_loss:.4f} acc {train_acc:.2f} | "
              f"dev OOD acc {m['ood_acc']:.2f} EER {m['ood_eer']:.2f} AUROC {m['ood_auroc']:.2f} | "
              f"known acc {m['known_acc']:.2f} loss {m['val_loss']:.4f} | open-set acc "
              f"{m['open_set_acc']:.2f} | SV EER {m['sv_eer']:.2f} TPR@0.1% {m['sv_tpr01']:.1f} | "
              f"HDB ARI {m['hdb_ari']:.3f} | "
              f"margin {margin:.3f} | {minutes:.1f} min"
              + (f"  -> NEW BEST {select} {best:.4f}, saved {best_path}" if saved else
                 f"  (best {select} {best} @ epoch {best_epoch})"), flush=True)
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, lr, train_loss, train_acc] +
                                   [m[k] for k in fields[4:-3]] + [round(margin, 4), round(minutes, 2), int(saved)])

        torch.save({"classifier": model.classifier.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1, "best": best, "best_epoch": best_epoch}, last_path)
        if (epoch + 1) % 10 == 0:
            torch.save(model.classifier.state_dict(),
                       os.path.join(args.out_folder, "checkpoint", f"epoch_{epoch + 1:02d}.pth"))

    if not os.path.isfile(best_path):
        print(f"[WARN] {select} was never computable; saving the last model as {best_path}")
        torch.save(model.classifier.state_dict(), best_path)
    print(f"[DONE] best {select} = {best} at epoch {best_epoch} -> {best_path}")


if __name__ == "__main__":
    main(parse_args())
