"""Train ONE (variant, seed) run.  Example:
    python -m src.train --variant E_full --seed 0 --epochs 30 --batch-size 32
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from src.config import DEFAULTS, VARIANTS
from src.dataset import make_loaders
from src.evaluate import measure_latency, predict
from src.losses import build_loss
from src.model import build_model
from src.utils import (compute_metrics, count_params, safe_log_loss, save_json, set_seed,
                       youden_threshold)
try:
    from tqdm import tqdm
except ImportError:                                  # tqdm is optional
    def tqdm(x, **kwargs):
        return x

def _plain(cfg):
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in cfg.items()}

def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):             # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)

def train_one_epoch(model, loader, criterion, opt, scaler, device, amp, accum):
    model.train()
    opt.zero_grad(set_to_none=True)
    total, n = 0.0, 0
    for i, (x, y) in enumerate(tqdm(loader, leave=False)):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss = criterion(logits.float(), y) / accum
        scaler.scale(loss).backward()
        if (i + 1) % accum == 0 or (i + 1) == len(loader):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        total += loss.item() * accum * x.size(0)
        n += x.size(0)
    return total / max(n, 1)

def run_training(cfg):
    cfg = {**DEFAULTS, **cfg}
    run_dir = Path(cfg["out_dir"]) / cfg["name"] / f"seed{cfg['seed']}"
    if (run_dir / "metrics.json").exists() and not cfg.get("overwrite"):
        print(f"[skip] {run_dir} already finished")
        with open(run_dir / "metrics.json") as f:
            return json.load(f)
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"
    print(f"\n=== {cfg['name']} | seed {cfg['seed']} | {cfg['backbone']} | device={device} | amp={amp}")

    train_loader, val_loader, test_loader, class_weights = make_loaders(cfg)
    model = build_model(cfg, pretrained=True).to(device)
    total_params, trainable_params = count_params(model)
    criterion = build_loss(cfg["loss"], class_weights.to(device))

    backbone_params = list(model.mid.parameters()) + list(model.deep.parameters())
    ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW(
        [{"params": backbone_params, "lr": cfg["lr"]},
         {"params": head_params, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
        weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = _make_scaler(amp)

    best_score, best_epoch, bad, history = (-1.0, -np.inf), -1, 0, []
    t0 = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss = train_one_epoch(model, train_loader, criterion, opt, scaler, device, amp,
                                  cfg["accum_steps"])
        sched.step()
        y_val, p_val = predict(model, val_loader, device, amp)
        vm = compute_metrics(y_val, p_val)
        vloss = safe_log_loss(y_val, p_val)
        auc = vm["auc"] if not np.isnan(vm["auc"]) else vm["accuracy"]
        score = (round(auc, 4), -vloss)          # select by val AUC, tie-break by val log-loss
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=vloss,
                            val_acc=vm["accuracy"], val_auc=vm["auc"], val_f1=vm["f1"]))
        print(f"epoch {epoch:02d} | train_loss {tr_loss:.4f} | val_loss {vloss:.4f} | "
              f"val_acc {vm['accuracy']:.4f} | val_auc {vm['auc']:.4f}")
        if score > best_score:
            best_score, best_epoch, bad = score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "cfg": _plain(cfg)}, run_dir / "best.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"early stopping at epoch {epoch} (best epoch {best_epoch})")
                break
    train_time = time.time() - t0

    # ---- Final evaluation using the checkpoint selected by validation performance.
    # Test results are reported separately from validation results.
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    y_val, p_val = predict(model, val_loader, device, amp)
    thr = youden_threshold(y_val, p_val)
    y_te, p_te = predict(model, test_loader, device, amp)
    np.savez(run_dir / "preds_test.npz", y=y_te, probs=p_te)
    np.savez(run_dir / "preds_val.npz", y=y_val, probs=p_val)

    result = dict(
        name=cfg["name"], seed=cfg["seed"], cfg=_plain(cfg),
        params_total=total_params, params_trainable=trainable_params,
        best_epoch=best_epoch, train_time_s=train_time,
        latency_ms=measure_latency(model, device, cfg["img_size"]),
        val=compute_metrics(y_val, p_val),
        test=compute_metrics(y_te, p_te, 0.5),
        test_valthr=compute_metrics(y_te, p_te, thr),
        history=history,
    )
    save_json(result, run_dir / "metrics.json")
    t = result["test"]
    print(f"TEST  acc {t['accuracy']:.4f} | f1 {t['f1']:.4f} | auc {t['auc']:.4f} | "
          f"recall {t['recall']:.4f} | spec {t['specificity']:.4f} | "
          f"params {total_params / 1e6:.2f}M | {result['latency_ms']:.1f} ms/img")
    return result

def add_common_args(ap):
    ap.add_argument("--backbone", default=DEFAULTS["backbone"], choices=["efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--accum-steps", type=int, default=DEFAULTS["accum_steps"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--img-size", type=int, default=DEFAULTS["img_size"])
    ap.add_argument("--patience", type=int, default=DEFAULTS["patience"])
    ap.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    ap.add_argument("--processed-dir", default=DEFAULTS["processed_dir"])
    ap.add_argument("--out", dest="out_dir", default=DEFAULTS["out_dir"])
    ap.add_argument("--no-amp", dest="amp", action="store_false", help="disable mixed precision")
    ap.add_argument("--smoke", action="store_true", help="tiny 1-epoch run to test the pipeline")
    ap.add_argument("--overwrite", action="store_true")
    return ap

def cfg_from_args(args):
    keys = ["backbone", "epochs", "batch_size", "accum_steps", "lr", "img_size", "patience",
            "num_workers", "processed_dir", "out_dir", "amp", "smoke", "overwrite"]
    cfg = {k: getattr(args, k) for k in keys}
    if cfg["smoke"]:
        cfg["epochs"] = 1
    return cfg

def main():
    ap = argparse.ArgumentParser(description="Train one variant with one seed.")
    ap.add_argument("--variant", default="E_full", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    add_common_args(ap)
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    cfg.update(VARIANTS[args.variant], name=args.variant, seed=args.seed)
    run_training(cfg)

if __name__ == "__main__":
    main()