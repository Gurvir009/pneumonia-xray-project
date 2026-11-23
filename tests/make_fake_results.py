import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Create fake finished runs (labels, probabilities, metrics.json) to test src/stats.py.
    python tests/make_fake_results.py --out /tmp/fake_results/ablation
"""
import argparse
from pathlib import Path

import numpy as np

from src.config import VARIANTS
from src.utils import compute_metrics, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/fake_results/ablation")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    y = np.array([0] * 234 + [1] * 390)
    for k, name in enumerate(VARIANTS):
        skill = 1.6 + 0.25 * k                     # later variants are slightly better
        for seed in range(3):
            logit = (2 * y - 1) * skill + rng.normal(0, 1.2, len(y))
            probs = 1 / (1 + np.exp(-logit))
            d = Path(a.out) / name / f"seed{seed}"
            d.mkdir(parents=True, exist_ok=True)
            np.savez(d / "preds_test.npz", y=y, probs=probs)
            save_json(dict(name=name, seed=seed, params_total=4_000_000 + k * 1000, latency_ms=10.0,
                           test=compute_metrics(y, probs)), d / "metrics.json")
    print("fake results written to", a.out)


if __name__ == "__main__":
    main()
