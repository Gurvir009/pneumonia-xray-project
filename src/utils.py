"""Seeding, metrics and small helpers."""
import json
import random
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)

def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

def compute_metrics(y_true, probs, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return dict(
        accuracy=float(accuracy_score(y_true, pred)),
        precision=float(precision_score(y_true, pred, zero_division=0)),
        recall=float(recall_score(y_true, pred, zero_division=0)),
        specificity=float(tn / (tn + fp)) if (tn + fp) else 0.0,
        f1=float(f1_score(y_true, pred, zero_division=0)),
        auc=float(roc_auc_score(y_true, probs)) if both else float("nan"),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold),
    )

def youden_threshold(y_true, probs) -> float:
    """Threshold maximising TPR - FPR (computed on the VALIDATION set only)."""
    y_true = np.asarray(y_true).astype(int)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, probs)
    best = int(np.argmax(tpr - fpr))
    t = float(thr[best])
    return t if np.isfinite(t) else 0.5

def safe_log_loss(y_true, probs) -> float:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    return float(log_loss(np.asarray(y_true).astype(int), p, labels=[0, 1]))

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)