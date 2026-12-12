"""Step 11 of protocol ARG-JMI-R1: Backbone B, DenseNet-121 fine-tuned on FIT thumbnails (Section 7.2).

  train(cfg)             fine-tune on FIT, select the epoch by TUNE macro-AUROC; resumes after a disconnect
  extract(cfg, roles)    penultimate 1024-d features for every role -> arrays/<role>_dense.npy
  extract_array(...)     same feature extractor for any (n,256,256) uint8 array (used locally for external cohorts)

Only FIT and TUNE labels are read (labels_dev). Test roles are passed through the frozen network without labels.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from r1_common import LABELS, TEST_ROLES, assert_not_sealed, json_write, labels_path_dev

HP = {  # Section 7.2, frozen
    "init": "torchvision densenet121 IMAGENET1K_V1",
    "input": "256px grayscale thumbnail -> 3 channels, ImageNet normalisation",
    "train_aug": "RandomResizedCrop(224, scale=(0.9, 1.0)) + RandomRotation(10)",
    "eval_tf": "CenterCrop(224)",
    "loss": "masked BCE over 14 labels (uncertain masked, blank negative)",
    "optimizer": "AdamW", "lr": 1e-4, "weight_decay": 1e-5, "batch_size": 32,
    "max_epochs": 6, "amp": True, "seed": 20261208,
    "selection": "best TUNE macro-AUROC (labels with both classes present)",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WORKERS = 0 if os.name == "nt" else 2  # Windows spawn cannot pickle from an interactive __main__


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
def load_role(cfg, role, local_dir=None):
    """ids from arrays/<role>.npz and a (local copy of the) thumbnail memmap."""
    root = Path(cfg["root"]) / "arrays"
    meta = np.load(root / f"{role}.npz", allow_pickle=False)
    src = root / f"{role}_thumbs.npy"
    if local_dir is not None:
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        dst = local_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            log("copying", src.name, "to local disk")
            shutil.copy(src, dst)
        src = dst
    return meta, np.load(src, mmap_mode="r")


def dev_labels(cfg, study_ids):
    """(y, mask) for the given studies from the CheXpert-labeller rows of labels_dev (Section 5)."""
    path = labels_path_dev(Path(cfg["root"]))
    assert_not_sealed(path)
    rows = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] == "chexpert":
                rows[r["study_id"]] = r
    y = np.zeros((len(study_ids), len(LABELS)), np.float32)
    m = np.zeros_like(y)
    for i, st in enumerate(study_ids):
        r = rows.get(str(st))
        if r is None:
            continue  # study without a label row: fully masked
        for j, lab in enumerate(LABELS):
            v = r[lab].strip()
            val = float(v) if v else 0.0
            if val == -1.0:
                continue
            m[i, j] = 1.0
            y[i, j] = 1.0 if val == 1.0 else 0.0
    return y, m


class ThumbDataset:
    def __init__(self, thumbs, y=None, m=None, train=False):
        import torchvision.transforms as T
        self.thumbs, self.y, self.m = thumbs, y, m
        aug = [T.RandomResizedCrop(224, scale=(0.9, 1.0), antialias=True), T.RandomRotation(10)] if train \
            else [T.CenterCrop(224)]
        self.tf = T.Compose(aug + [T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.thumbs)

    def __getitem__(self, i):
        import torch
        x = torch.from_numpy(np.array(self.thumbs[i], dtype=np.float32) / 255.0)[None].expand(3, -1, -1)
        x = self.tf(x)
        if self.y is None:
            return x
        return x, torch.from_numpy(self.y[i]), torch.from_numpy(self.m[i])


# ----------------------------------------------------------------------------- model
def build_model():
    import torch.nn as nn
    from torchvision.models import DenseNet121_Weights, densenet121
    net = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
    net.classifier = nn.Linear(net.classifier.in_features, len(LABELS))
    return net


def features(net, x):
    import torch.nn.functional as F
    return F.adaptive_avg_pool2d(F.relu(net.features(x)), 1).flatten(1)


def macro_auroc(p, y, m):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for j in range(y.shape[1]):
        keep = m[:, j] > 0
        if keep.sum() and 0 < y[keep, j].sum() < keep.sum():
            aucs.append(roc_auc_score(y[keep, j], p[keep, j]))
    return float(np.mean(aucs)), len(aucs)


def predict(net, loader, device, want_features=False):
    import torch
    net.eval()
    out = []
    with torch.inference_mode():
        for batch in loader:
            x = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                z = features(net, x) if want_features else torch.sigmoid(net(x))
            out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def fingerprint(fit_ids, tune_ids):
    blob = json.dumps({"fit": sorted(map(str, fit_ids)), "tune": sorted(map(str, tune_ids)), "hp": HP},
                      sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


# ----------------------------------------------------------------------------- training
def train(cfg, local_dir="/content/r1_local", workers=WORKERS):
    import torch
    from torch.utils.data import DataLoader
    torch.manual_seed(HP["seed"])
    np.random.seed(HP["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        log("WARNING: no GPU; training on CPU will be very slow")
    out = Path(cfg["root"]) / "densenet"
    out.mkdir(parents=True, exist_ok=True)

    fit_meta, fit_th = load_role(cfg, "FIT", local_dir)
    tune_meta, tune_th = load_role(cfg, "TUNE", local_dir)
    fy, fm = dev_labels(cfg, fit_meta["study_id"])
    ty, tm = dev_labels(cfg, tune_meta["study_id"])
    keep = fm.sum(1) > 0
    log(f"FIT {keep.sum()} labelled studies ({(~keep).sum()} without labels dropped); TUNE {len(ty)}")
    fp = fingerprint(fit_meta["study_id"][keep], tune_meta["study_id"])

    batch = HP["batch_size"]
    while True:
        try:
            net = build_model().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
            scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and HP["amp"]))
            state = {"epoch": 0, "history": [], "best_auc": -1.0}
            last = out / "last.pt"
            if last.exists():
                ck = torch.load(last, map_location=device, weights_only=False)
                if ck["fingerprint"] != fp:
                    raise RuntimeError("Checkpoint was trained on different data or settings; move it away first.")
                net.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                scaler.load_state_dict(ck["scaler"])
                state = ck["state"]
                log(f"resumed at epoch {state['epoch']}")
            idx = np.flatnonzero(keep)
            train_ds = torch.utils.data.Subset(ThumbDataset(fit_th, fy, fm, train=True), idx)
            tune_dl = DataLoader(ThumbDataset(tune_th, ty, tm), batch_size=64, num_workers=workers)
            for epoch in range(state["epoch"], HP["max_epochs"]):
                g = torch.Generator().manual_seed(HP["seed"] + epoch)
                dl = DataLoader(train_ds, batch_size=batch, shuffle=True, generator=g, num_workers=workers,
                                drop_last=True, pin_memory=(device == "cuda"))
                net.train()
                t0, total, n = time.time(), 0.0, 0
                for x, yb, mb in dl:
                    x, yb, mb = x.to(device), yb.to(device), mb.to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device, enabled=(device == "cuda" and HP["amp"])):
                        logits = net(x)
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(
                        logits.float(), yb, reduction="none") * mb).sum() / mb.sum().clamp_min(1)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    total += float(loss)
                    n += 1
                p = predict(net, tune_dl, device)
                auc, k = macro_auroc(p, ty, tm)
                state["history"].append({"epoch": epoch + 1, "train_loss": total / max(n, 1), "tune_macro_auroc": auc,
                                         "labels_scored": k, "batch_size": batch, "minutes": (time.time() - t0) / 60})
                log(state["history"][-1])
                state["epoch"] = epoch + 1
                if auc > state["best_auc"]:
                    state["best_auc"] = auc
                    torch.save({"model": net.state_dict(), "epoch": epoch + 1, "tune_macro_auroc": auc,
                                "fingerprint": fp, "hp": HP}, out / "best.pt")
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "state": state, "fingerprint": fp}, out / "last.tmp.pt")
                (out / "last.tmp.pt").replace(last)
            break
        except torch.cuda.OutOfMemoryError:
            if batch <= 4:
                raise
            batch //= 2
            log(f"CUDA OOM; retrying with batch {batch} (deviation logged in history)")
            torch.cuda.empty_cache()
    json_write(out / "training_summary.json", {"hp": HP, "fingerprint": fp, "state": state,
                                               "fit_studies": int(keep.sum()), "tune_studies": int(len(ty))})
    return state


# ----------------------------------------------------------------------------- features
def _best_net(cfg, device):
    import torch
    ck = torch.load(Path(cfg["root"]) / "densenet" / "best.pt", map_location=device, weights_only=False)
    net = build_model().to(device)
    net.load_state_dict(ck["model"])
    return net.eval(), ck


def extract_array(net, thumbs, device, workers=WORKERS):
    from torch.utils.data import DataLoader
    dl = DataLoader(ThumbDataset(thumbs), batch_size=64, num_workers=workers)
    z = predict(net, dl, device, want_features=True)
    assert z.shape == (len(thumbs), 1024) and np.isfinite(z).all()
    return z.astype(np.float32)


def extract(cfg, roles=("FIT", "TUNE", "GATE_FIT", "CALIBRATION"), local_dir="/content/r1_local", workers=WORKERS):
    import torch
    if set(roles) & set(TEST_ROLES):
        reg = Path(cfg["root"]) / "osf_registration.json"
        if not reg.exists() or not json.loads(reg.read_text()).get("doi", "").strip():
            raise PermissionError("Test roles are locked until arg_r1/osf_registration.json holds the OSF DOI.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, ck = _best_net(cfg, device)
    out = Path(cfg["root"]) / "arrays"
    for role in roles:
        target = out / f"{role}_dense.npy"
        if target.exists():
            continue
        _, th = load_role(cfg, role, local_dir)
        z = extract_array(net, th, device, workers)
        np.save(Path(str(target) + ".tmp.npy"), z)
        Path(str(target) + ".tmp.npy").replace(target)
        log(f"{role}: features {z.shape}")
    man = out / "dense_features_manifest.json"
    done = json.loads(man.read_text())["roles"] if man.exists() else []
    json_write(man, {"checkpoint_epoch": ck["epoch"], "tune_macro_auroc": ck["tune_macro_auroc"],
                     "fingerprint": ck["fingerprint"], "roles": sorted(set(done) | set(roles))})
