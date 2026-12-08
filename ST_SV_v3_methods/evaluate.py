"""
Evaluate the best checkpoint from train.py -- all four open-set approaches from one checkpoint.

  1. the unseen detector (--ood_method, default knn) is fitted on the TRAIN clips (all by default)
  2. the known/unseen threshold is set at the EER point of the DEV set
  3. approach 1, CLOSED-SET + REJECTION: argmax over the known generators, rejected as UNSEEN if
     ood_score >= threshold. Main detector in summary.txt; EVERY detector (knn, nsd, msp, maxlogit,
     energy) side by side in openset_detectors.csv / .txt
  4. approaches 2-4, VERIFICATION with fingerprints + cosine:
       random-pair SV EER (stlib/sv.py)                      -> summary.txt "SV EER"
       claim-based enrolment R = 1, 5 (paper, stlib/enrol.py) -> enrol.txt, summary.txt
  5. for dev, eval and (optionally) test it writes into <out_folder>/results/:
       <split>_in_domain_report.txt   per-system report on clips from known systems
       <split>_ood_report.txt         known-vs-unseen detection with the dev threshold
       <split>_predictions.csv        one row per clip (predicted system or UNSEEN)
       openset_detectors.csv/.txt     approach 1 with every rejection score
       enrol.txt                      claim-based enrolment (all systems, and unseen systems only)
       summary.json / summary.txt     all numbers in one place
  A checkpoint other than best_model.pth (--model_path) writes to results_<name>/ instead.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.metrics import classification_report

from stlib.data import CSVAudioDataset, drop_missing, read_split_csv
from stlib.engine import extract, make_loader
from stlib.models import build_from_config
from stlib.enrol import enrol_line, enrol_metrics
from stlib.ood import OOD_METHODS, compute_metrics, make_detector
from stlib.sv import sv_metrics


def parse_args():
    p = argparse.ArgumentParser("Source tracing evaluation")
    p.add_argument("--out_folder", default="exp/run1", help="Folder written by train.py")
    p.add_argument("--model_path", default=None, help="Default: <out_folder>/best_model.pth")
    p.add_argument("--train_dir", required=True)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--dev_dir", required=True)
    p.add_argument("--dev_csv", required=True)
    p.add_argument("--eval_dir", default="")
    p.add_argument("--eval_csv", default="")
    p.add_argument("--test_dir", default="")
    p.add_argument("--test_csv", default="")
    p.add_argument("--batch_size", type=int, default=None, help="Default: 2 x training batch size")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--nsd_train_per_class", type=int, default=-1,
                   help="Train clips per known system used to fit the detector (-1 = all)")
    p.add_argument("--ood_method", choices=OOD_METHODS, default=None,
                   help="main unseen detector (default: the one used in training, else knn)")
    p.add_argument("--knn_k", type=int, default=None)
    p.add_argument("--enrol_r", default="1,5", help="enrolment sizes R for the claim-based protocol")
    p.add_argument("--enrol_draws", type=int, default=5, help="random enrolment draws per R")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def run_split(model, df, known, cfg, args, device, name):
    ds = CSVAudioDataset(df, known, cfg["num_samples"], max_per_class=cfg.get("max_per_class", -1),
                         seed=cfg["seed"])
    out = extract(model, make_loader(ds, args.batch_size, args.num_workers), device, desc=name)
    out["df"] = ds.df.iloc[out["index"]].reset_index(drop=True)
    return out


def main(args):
    cfg_path = os.path.join(args.out_folder, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    known = cfg["known_systems"]
    args.batch_size = args.batch_size or cfg["eval_batch_size"]
    model_path = args.model_path or os.path.join(args.out_folder, "best_model.pth")
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tag = os.path.splitext(os.path.basename(model_path))[0]
    res_dir = os.path.join(args.out_folder, "results" if tag == "best_model" else f"results_{tag}")
    ood_method = args.ood_method or cfg.get("ood_method", "nsd")   # runs trained before this version used NSD
    knn_k = args.knn_k or cfg.get("knn_k", 5)
    os.makedirs(res_dir, exist_ok=True)

    model = build_from_config(cfg).to(device)
    sd = torch.load(model_path, map_location=device)
    model.classifier.load_state_dict(sd["classifier"] if "classifier" in sd else sd)  # last.pth works too
    model.eval()
    print(f"[INFO] {cfg['model_type']} model {model_path} | head {cfg.get('head', 'softmax')}"
          + (f" (mining {cfg.get('mining')})" if cfg.get("head") == "pair" else "")
          + f" | fingerprint dim {model.fingerprint_dim} | detector {ood_method} | {len(known)} known systems | "
          f"batch_size {args.batch_size} | device {device}")

    path_col, system_col = cfg["path_col"], cfg["system_col"]
    splits = {"dev": (args.dev_dir, args.dev_csv), "eval": (args.eval_dir, args.eval_csv),
              "test": (args.test_dir, args.test_csv)}
    dfs = {}
    for name, (d, c) in splits.items():
        if c:
            dfs[name], _ = drop_missing(read_split_csv(c, d, path_col, system_col), name)

    # NSD fitted on train
    train_df, _ = drop_missing(read_split_csv(args.train_csv, args.train_dir, path_col, system_col), "train")
    train_df = train_df[train_df["system"].isin(known)]
    train_ds = CSVAudioDataset(train_df, known, cfg["num_samples"],
                               max_per_class=args.nsd_train_per_class, seed=cfg["seed"])
    print(f"[INFO] Fitting the detectors on {len(train_ds)} train clips")
    bank = extract(model, make_loader(train_ds, args.batch_size, args.num_workers), device,
                   desc="train (detector)")
    dets = {name: make_detector(name, knn_k).fit(bank["hidden"], bank["logits"]) for name in OOD_METHODS}
    nsd = dets[ood_method]   # main detector (the name "nsd" is kept from the original code)

    outputs = {name: run_split(model, df, known, cfg, args, device, name) for name, df in dfs.items()}

    dev = outputs["dev"]
    dev_score = nsd.ood_score(dev["hidden"], dev["logits"])
    dev_m = compute_metrics(dev["labels"], dev["logits"], dev_score)
    threshold = dev_m["threshold"]
    print(f"[INFO] {ood_method} dev EER {dev_m['ood_eer']:.2f}% -> threshold {threshold:.6g} (ood_score >= threshold = UNSEEN)")

    summary, lines = {}, []
    for name, o in outputs.items():
        score = nsd.ood_score(o["hidden"], o["logits"])
        m = dev_m if name == "dev" else compute_metrics(o["labels"], o["logits"], score, threshold)
        m.update(sv_metrics(o["hidden"], o["df"]["system"].to_numpy(), center=bank["hidden"].mean(0),
                            seed=cfg["seed"]))
        summary[name] = m
        labels, pred = o["labels"], o["logits"].argmax(1)
        known_mask = labels >= 0

        # per-system report on known-system clips
        if known_mask.any():
            ids = np.unique(np.concatenate([labels[known_mask], pred[known_mask]]))
            rep = classification_report(labels[known_mask], pred[known_mask], labels=ids,
                                        target_names=[known[i] for i in ids], zero_division=0, digits=4)
            with open(os.path.join(res_dir, f"{name}_in_domain_report.txt"), "w") as f:
                f.write(rep)

        # known vs unseen report
        flagged = score >= threshold if np.isfinite(threshold) else np.zeros(len(score), bool)
        if (~known_mask).any() and known_mask.any():
            rep = classification_report((~known_mask).astype(int), flagged.astype(int),
                                        target_names=["known (0)", "unseen (1)"], zero_division=0, digits=4)
            with open(os.path.join(res_dir, f"{name}_ood_report.txt"), "w") as f:
                f.write(f"EER {m['ood_eer']:.2f}% | AUROC {m['ood_auroc']:.2f}% | accuracy "
                        f"{m['ood_acc']:.2f}% | threshold (from dev) {threshold:.4f}\n\n{rep}")

        prob = softmax(o["logits"], axis=1)
        pd.DataFrame({
            "path": o["df"]["path"], "true_system": o["df"]["system"],
            "true_is_unseen": (~known_mask).astype(int),
            "closest_known_system": [known[i] for i in pred], "max_prob": prob.max(1).round(4),
            "ood_score": score.round(5), "pred_unseen": flagged.astype(int),
            "prediction": np.where(flagged, "UNSEEN", [known[i] for i in pred]),
        }).to_csv(os.path.join(res_dir, f"{name}_predictions.csv"), index=False)

        line = (f"{name.upper():5s} n={m['n']} (known {m['n_known']}, unseen {m['n_unseen']}) | "
                f"known-system acc {m['known_acc']:.2f} | {ood_method} OOD acc {m['ood_acc']:.2f} "
                f"EER {m['ood_eer']:.2f} AUROC {m['ood_auroc']:.2f} | open-set acc {m['open_set_acc']:.2f} | "
                f"SV EER {m['sv_eer']:.2f} TPR@1%FPR {m['sv_tpr1']:.1f} TPR@0.1%FPR {m['sv_tpr01']:.1f}")
        lines.append(line)
        print(line)

    # ---- approach 1 with every rejection score (threshold of each from dev)
    rows = []
    for dname, det in dets.items():
        dscore = det.ood_score(dev["hidden"], dev["logits"])
        thr = compute_metrics(dev["labels"], dev["logits"], dscore)["threshold"]
        for name, o in outputs.items():
            mm = compute_metrics(o["labels"], o["logits"], det.ood_score(o["hidden"], o["logits"]), thr)
            rows.append({"split": name, "detector": dname, "auroc": mm["ood_auroc"], "eer": mm["ood_eer"],
                         "ood_acc": mm["ood_acc"], "open_set_acc": mm["open_set_acc"],
                         "known_acc": mm["known_acc"], "threshold": thr})
    ot = pd.DataFrame(rows)
    ot.to_csv(os.path.join(res_dir, "openset_detectors.csv"), index=False)
    with open(os.path.join(res_dir, "openset_detectors.txt"), "w") as f:
        f.write("Approach 1 (closed-set + rejection): argmax over known generators, UNSEEN if score >= "
                "dev-EER threshold\n\n" + ot.round(2).to_string(index=False) + "\n")
    print("\n[closed-set + rejection, every detector]\n" + ot.round(2).to_string(index=False))

    # ---- claim-based enrolment (paper protocol)
    enrol_lines = []
    for name, o in outputs.items():
        systems = o["df"]["system"].to_numpy()
        unseen = o["labels"] < 0
        summary[name]["enrol"] = {}
        for R in (int(r) for r in str(args.enrol_r).split(",") if r.strip()):
            for sub, mask in (("all", np.ones(len(systems), bool)), ("unseen", unseen)):
                em = enrol_metrics(o["hidden"][mask], systems[mask], R, args.enrol_draws, cfg["seed"])
                if em is None:
                    continue
                summary[name]["enrol"][f"{sub}_R{R}"] = em
                enrol_lines.append(enrol_line(f"{name.upper()} {sub}", em))
    with open(os.path.join(res_dir, "enrol.txt"), "w") as f:
        f.write("Claim-based enrolment: every generator = claim, R enrolled clips, score = max cosine\n\n"
                + "\n".join(enrol_lines) + "\n")
    print("\n[claim-based enrolment]\n" + "\n".join(enrol_lines))
    lines += ["", "ENROL (claim-based, paper protocol):"] + enrol_lines

    with open(os.path.join(res_dir, "summary.json"), "w") as f:
        json.dump({"model_path": model_path, "ood_method": ood_method, "threshold_from_dev": threshold,
                   **summary}, f, indent=2)
    with open(os.path.join(res_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[DONE] results in {res_dir}")


if __name__ == "__main__":
    main(parse_args())
