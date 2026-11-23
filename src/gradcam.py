"""Grad-CAM visualisation of correct and wrong test predictions.

    python -m src.gradcam --ckpt results/ablation/E_full/seed0/best.pt --out results/gradcam.png
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from src.dataset import MEAN, STD, XrayDataset, build_transforms
from src.evaluate import load_model_from_ckpt, predict

def grad_cam(model, x, target_class):
    store = {}
    handle = model.cam_layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.zero_grad()
    logits = model(x)
    handle.remove()
    act = store["a"]
    grads = torch.autograd.grad(logits[0, target_class], act)[0]
    w = grads[0].mean(dim=(1, 2))
    cam = F.relu((w[:, None, None] * act[0].detach()).sum(0))
    return (cam / (cam.max() + 1e-8)).cpu()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--n", type=int, default=8, help="number of images (half correct, half wrong if available)")
    ap.add_argument("--out", default="results/gradcam.png")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_ckpt(a.ckpt, device)
    root = Path(a.processed)
    df = pd.read_csv(root / "meta.csv")
    df = df[df["split"] == "test"].reset_index(drop=True)
    size = cfg["img_size"]
    tf = build_transforms(size, "none")
    ds = XrayDataset(df, root, tf)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    y, p = predict(model, loader, device)
    pred = (p >= 0.5).astype(int)

    rng = np.random.default_rng(a.seed)
    right, wrong = np.where(pred == y)[0], np.where(pred != y)[0]
    k_wrong = min(len(wrong), a.n // 2)
    idx = list(rng.choice(wrong, k_wrong, replace=False)) if k_wrong else []
    k_right = min(len(right), a.n - len(idx))
    idx += list(rng.choice(right, k_right, replace=False)) if k_right else []

    names = {0: "NORMAL", 1: "PNEUMONIA"}
    fig, axes = plt.subplots(2, len(idx), figsize=(2.4 * len(idx), 5.2))
    axes = np.atleast_2d(axes).reshape(2, -1)
    mean, std = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    for col, i in enumerate(idx):
        x, label = ds[int(i)]
        xb = x[None].to(device)
        cam = grad_cam(model, xb, int(pred[i]))
        cam = F.interpolate(cam[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
        img = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"true: {names[int(label)]}", fontsize=8)
        axes[1, col].imshow(img)
        axes[1, col].imshow(cam.numpy(), cmap="jet", alpha=0.45)
        ok = "correct" if pred[i] == label else "WRONG"
        axes[1, col].set_title(f"pred: {names[int(pred[i])]} ({p[i]:.2f})\n{ok}", fontsize=8)
        for r in (0, 1):
            axes[r, col].axis("off")
    plt.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(a.out, dpi=200)
    print(f"Saved {a.out}")

if __name__ == "__main__":
    main()