"""Prediction helpers + a small CLI to evaluate a saved checkpoint."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from src.dataset import make_eval_loader, make_loaders
from src.model import build_model
from src.utils import compute_metrics

@torch.no_grad()
def predict(model, loader, device, amp=False):
    """Returns (labels, probability of class 1 = PNEUMONIA)."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=bool(amp) and device.type == "cuda"):
            logits = model(x)
        ps.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)

def load_model_from_ckpt(path, device):
    ckpt = torch.load(path, map_location=device)
    cfg = ckpt["cfg"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg

@torch.no_grad()
def measure_latency(model, device, img_size=224, iters=50):
    """Milliseconds per image at batch size 1 (model only, no data loading)."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0

def main():
    ap = argparse.ArgumentParser(description="Evaluate one checkpoint.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--processed", default="data/processed",help="processed dataset folder containing meta.csv")
    ap.add_argument("--external", default=None, help="external dataset folder containing meta.csv")
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model_from_ckpt(args.ckpt, device)
    print(f"Evaluating on: {device}")
    if args.external:
        root = Path(args.external)
        loader = make_eval_loader(root / "meta.csv", root, cfg["img_size"], 64, args.num_workers)
    else:
        c = dict(cfg, processed_dir=args.processed, num_workers=args.num_workers, smoke=False)
        _, _, loader, _ = make_loaders(c)
    y, p = predict(model, loader, device, amp=False)
    for k, v in compute_metrics(y, p).items():
        print(f"{k:12s}: {v:.4f}" if isinstance(v, float) else f"{k:12s}: {v}")

if __name__ == "__main__":
    main()