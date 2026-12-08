import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from stlib.data import seed_worker

# Fewer progress-bar updates when the output goes to a log file (keeps logs small)
TQDM_KW = {"mininterval": 0.5 if sys.stderr.isatty() else 60, "dynamic_ncols": True}


def make_loader(dataset, batch_size, num_workers, shuffle=False, drop_last=False, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=g,
                      persistent_workers=False)


@torch.no_grad()
def extract(model, loader, device, desc="Extract"):
    """Hidden states (B,160), logits, labels and dataset indices for every clip."""
    model.eval()
    hidden, logits, labels, index = [], [], [], []
    for wav, y, idx in tqdm(loader, desc=desc, **TQDM_KW):
        h, out = model(wav.to(device, non_blocking=True))
        hidden.append(h.float().cpu().numpy())
        logits.append(out.float().cpu().numpy())
        labels.append(np.asarray(y))
        index.append(np.asarray(idx))
    return {k: np.concatenate(v) for k, v in
            (("hidden", hidden), ("logits", logits), ("labels", labels), ("index", index))}
