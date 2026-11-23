"""
Prepare an external dataset for evaluating pneumonia classification models.

Supported datasets:
- folder: datasets with Normal and Pneumonia subfolders
- rsna: RSNA Pneumonia Detection Challenge (DICOM)
- cohen: Cohen COVID-19 chest X-ray dataset

Images are resized to 256x256 grayscale PNG files.

Output:
- meta.csv containing path and label
- images/ containing processed images

Labels:
0 = NORMAL
1 = PNEUMONIA

External datasets are used for evaluation only, not model training.
Always inspect metadata and class counts before evaluation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
EXTS = {".jpeg", ".jpg", ".png"}

def save_image(src: Path, dst: Path, size: int):
    if src.suffix.lower() == ".dcm":
        import pydicom
        arr = pydicom.dcmread(str(src)).pixel_array.astype(np.float32)
        arr = (arr - arr.min()) / max(float(arr.max() - arr.min()), 1e-6) * 255.0
        img = Image.fromarray(arr.astype(np.uint8))
    else:
        img = Image.open(src).convert("L")
    img.resize((size, size), Image.Resampling.LANCZOS).save(dst, compress_level=1)

def sample(items, k, seed=0):
    if k and len(items) > k:
        idx = np.random.default_rng(seed).choice(len(items), k, replace=False)
        return [items[i] for i in sorted(idx)]
    return items

def collect_folder(a):
    root = Path(a.root)

    def find(name):
        hits = [d for d in root.rglob("*") if d.is_dir() and d.name == name]
        if not hits:
            raise FileNotFoundError(f"no folder named '{name}' under {root}")
        return hits[0]

    items = []
    for name, label in ((a.normal_dir, 0), (a.pneumonia_dir, 1)):
        files = sorted(f for f in find(name).rglob("*") if f.suffix.lower() in EXTS)
        items += [(f, label) for f in sample(files, a.max_per_class)]
    return items

def collect_rsna(a):
    root = Path(a.root)
    info = pd.read_csv(root / "stage_2_detailed_class_info.csv").drop_duplicates("patientId")
    info = info[info["class"].isin(["Normal", "Lung Opacity"])]
    items = []
    for cls, label in (("Normal", 0), ("Lung Opacity", 1)):
        ids = sorted(info[info["class"] == cls]["patientId"])
        items += [(root / "stage_2_train_images" / f"{i}.dcm", label) for i in sample(ids, a.max_per_class)]
    return items

def collect_cohen(a):
    root = Path(a.root)
    md = pd.read_csv(root / "metadata.csv")
    md = md[md["view"].isin(["PA", "AP"])]
    items = []
    for _, r in md.iterrows():
        f = str(r["finding"]).strip()
        label = 1 if "Pneumonia" in f else (0 if f == "No Finding" else None)
        if label is not None:
            image_path = root / "images" / r["filename"]
            if image_path.exists():
                items.append((image_path, label))
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["folder", "rsna", "cohen"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max-per-class", type=int, default=1500)
    ap.add_argument("--normal-dir", default="Normal")
    ap.add_argument("--pneumonia-dir", default="Viral Pneumonia")
    a = ap.parse_args()

    items = {"folder": collect_folder, "rsna": collect_rsna, "cohen": collect_cohen}[a.mode](a)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (src, label) in enumerate(items):
        if not Path(src).exists():
            continue
        rel = Path("images") / f"{i:05d}_{label}.png"
        save_image(Path(src), out / rel, a.size)
        rows.append(dict(path=rel.as_posix(), label=label))
    df = pd.DataFrame(rows)
    df.to_csv(out / "meta.csv", index=False)
    print(df["label"].value_counts().rename({0: "NORMAL", 1: "PNEUMONIA"}))
    print(f"Saved {len(df)} images + {out / 'meta.csv'}")

if __name__ == "__main__":
    main()