"""Create a tiny fake copy of the Kaggle folder layout to test the pipeline without downloading.
    python tests/make_fake_kaggle.py --out /tmp/fake_raw
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/fake_raw")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    base = Path(a.out) / "chest_xray"
    plan = {"train": (60, 120), "val": (4, 4), "test": (30, 50)}   # (normal, pneumonia)
    for split, (n_norm, n_pn) in plan.items():
        for cls, n in (("NORMAL", n_norm), ("PNEUMONIA", n_pn)):
            d = base / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                if cls == "NORMAL":
                    name = f"IM-{1000 + i // 2:04d}-{i % 2 + 1:04d}.jpeg"
                else:
                    kind = "bacteria" if i % 2 else "virus"
                    name = f"person{100 + i // 3}_{kind}_{i}.jpeg"
                arr = rng.integers(0, 255, (300, 400), dtype=np.uint8)
                Image.fromarray(arr).save(d / name)
    print(f"Fake dataset written to {base}")


if __name__ == "__main__":
    main()
