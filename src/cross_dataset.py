"""Cross-dataset validation on an external dataset (no fine-tuning).

    python -m src.cross_dataset --results results/ablation --external data/external/cohen \
        --name cohen --variants A_baseline E_full
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from src.dataset import make_eval_loader
from src.evaluate import load_model_from_ckpt, predict
from src.utils import compute_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/ablation")
    ap.add_argument("--external", required=True, help="external dataset folder containing meta.csv")
    ap.add_argument("--name", required=True)
    ap.add_argument("--variants", nargs="+", default=["A_baseline", "E_full"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = Path(a.external)
    pred_dir = Path(a.results).parent / "cross" / a.name
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for v in a.variants:
        for ckpt in sorted((Path(a.results) / v).glob("seed*/best.pt")):
            model, cfg = load_model_from_ckpt(ckpt, device)
            loader = make_eval_loader(ext / "meta.csv", ext, cfg["img_size"], a.batch_size, a.num_workers)
            y, p = predict(model, loader, device, amp=False)
            np.savez(pred_dir / f"{v}_{ckpt.parent.name}.npz", y=y, probs=p)
            m = compute_metrics(y, p)
            with open(ckpt.parent / "metrics.json") as f:
                internal = json.load(f)["test"]["accuracy"]
            rows.append((v, ckpt.parent.name, internal, m))
            print(f"{v:15s} {ckpt.parent.name}: acc {m['accuracy']:.4f} auc {m['auc']:.4f} "
                  f"(in-domain acc {internal:.4f})")

    L = [f"# Cross-dataset results on '{a.name}' (trained on Kermany, no fine-tuning)", "",
         "| Variant | Seeds | In-domain acc | External acc | Drop (pts) | Recall | Specificity | F1 | AUC |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in a.variants:
        rs = [r for r in rows if r[0] == v]
        if not rs:
            continue

        def ms(vals):
            vals = np.array(vals) * 100
            return f"{vals.mean():.2f} +/- {vals.std(ddof=1) if len(vals) > 1 else 0:.2f}"
        internal = np.mean([r[2] for r in rs]) * 100
        ext_acc = np.mean([r[3]["accuracy"] for r in rs]) * 100
        L.append(f"| {v} | {len(rs)} | {internal:.2f} | " + ms([r[3]["accuracy"] for r in rs]) +
                 f" | {internal - ext_acc:.2f} | " + " | ".join(ms([r[3][k] for r in rs])
                                                               for k in ("recall", "specificity", "f1", "auc")) + " |")
    out = Path(a.results).parent / f"cross_dataset_{a.name}.md"
    out.write_text("\n".join(L))
    print("\n".join(L))
    print(f"\nSaved {out}")

if __name__ == "__main__":
    main()