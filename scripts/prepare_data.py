"""Prepare the chest X-ray dataset and create the metadata file.
Usage:
    python scripts/prepare_data.py --raw data/raw --out data/processed
"""
import argparse
import re
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
EXTS = {".jpeg", ".jpg", ".png"}

def find_root(raw: Path) -> Path:
    for p in sorted(raw.rglob("train")):
        if "__MACOSX" in p.parts:
            continue
        if p.is_dir() and (p.parent / "test").is_dir():
            return p.parent
    raise FileNotFoundError(f"Could not find a folder with train/ and test/ inside {raw}")

def group_id(name: str) -> str:
    """Extract an approximate patient group from the image filename."""
    m = re.search(r"person(\d+)", name, re.I)
    if m:
        return f"P{m.group(1)}"
    m = re.search(r"IM-(\d+)", name, re.I)
    if m:
        return f"N{m.group(1)}"
    return name

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder where the Kaggle zip was extracted")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root, out = find_root(Path(args.raw)), Path(args.out)
    print(f"Dataset root: {root}")
    rows = []
    for split in ("train", "val", "test"):
        for cls, label in (("NORMAL", 0), ("PNEUMONIA", 1)):
            files = sorted(f for f in (root / split / cls).glob("*") if f.suffix.lower() in EXTS)
            for f in files:
                rel = Path("images") / split / cls / (f.stem + ".png")
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    img = Image.open(f).convert("L").resize((args.size, args.size), Image.Resampling.LANCZOS)
                    img.save(dst, compress_level=1)
                low = f.name.lower()
                subtype = "normal" if label == 0 else ("bacteria" if "bacteria" in low else
                                                       "virus" if "virus" in low else "pneumonia")
                rows.append(dict(path=rel.as_posix(), label=label, subtype=subtype,
                                 group=group_id(f.name), official_split=split))
            print(f"  {split:5s} {cls:9s}: {len(files)}")

    df = pd.DataFrame(rows)
    df["split"] = "test"
    pool = df[df["official_split"] != "test"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    _, val_idx = next(sgkf.split(pool, pool["label"], pool["group"]))
    df["split"] = df["official_split"].map(lambda s: "test" if s == "test" else "train")
    df.loc[pool.index[val_idx], "split"] = "val"

    # sanity check: no identified group appears in multiple splits
    groups = {
        split: set(df[df.split == split]["group"])
        for split in ("train", "val", "test")
        }

    assert not (groups["train"] & groups["val"]), "Train/val group overlap!"
    assert not (groups["train"] & groups["test"]), "Train/test group overlap!"
    assert not (groups["val"] & groups["test"]), "Val/test group overlap!"
    df.to_csv(out / "meta.csv", index=False)
    print("\nSplit sizes (label 0 = NORMAL, 1 = PNEUMONIA):")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\nSaved {out / 'meta.csv'}")

if __name__ == "__main__":
    main()