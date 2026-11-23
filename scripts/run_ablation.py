"""Run ablation variants across five random seeds.

Completed runs are skipped, allowing experiments to continue after interruptions.

Example:
    python scripts/run_ablation.py --backbone efficientnet_b0 \
        --seeds 0 1 2 3 4 --epochs 30 --batch-size 32
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import VARIANTS                                   # noqa: E402
from src.train import add_common_args, cfg_from_args, run_training  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    add_common_args(ap)
    args = ap.parse_args()
    base = cfg_from_args(args)

    rows = []
    for seed in args.seeds:                 # seed-major order: every variant gets seed 0 first
        for name in args.variants:
            cfg = dict(base, **VARIANTS[name], name=name, seed=seed)
            res = run_training(cfg)
            rows.append((name, seed, res["test"]["accuracy"], res["test"]["f1"], res["test"]["auc"]))

    print("\n" + "=" * 60)
    print(f"{'variant':16s} {'seed':>4s} {'acc':>8s} {'f1':>8s} {'auc':>8s}")
    for name, seed, acc, f1, auc in rows:
        print(f"{name:16s} {seed:4d} {acc:8.4f} {f1:8.4f} {auc:8.4f}")

if __name__ == "__main__":
    main()