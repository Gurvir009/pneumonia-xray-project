"""Dataset, transforms and data loaders (reads the pre-resized images from prepare_data.py)."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def build_transforms(img_size: int, aug: str):
    norm = T.Normalize(MEAN, STD)
    if aug == "none":                      # validation / test / external data
        return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), norm])
    if aug == "basic":
        ops = [T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
               T.RandomRotation(8),
               T.ToTensor(), norm]
    elif aug == "strong":
        ops = [T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
               T.RandomRotation(12),
               T.RandomAffine(0, translate=(0.05, 0.05), shear=5),
               T.ColorJitter(brightness=0.3, contrast=0.3),
               T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
               T.ToTensor(), norm,
               T.RandomErasing(p=0.25, scale=(0.02, 0.08), value=0)]
    else:
        raise ValueError(f"Unknown aug level: {aug}")
    return T.Compose(ops)                  # no horizontal flip: heart side matters in chest X-rays

class XrayDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root, transform):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image_path = self.root / self.paths[i]
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                return self.transform(img), self.labels[i]
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {image_path}") from e

def _loader(ds, batch_size, shuffle, num_workers, seed=0, drop_last=False):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last,
                      persistent_workers=num_workers > 0, generator=g)

def make_loaders(cfg):
    """Returns train/val/test loaders and class weights computed from the TRAIN split only."""
    root = Path(cfg["processed_dir"])
    df = pd.read_csv(root / "meta.csv")
    required = {"path", "label", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"meta.csv must contain columns: {sorted(required)}")

    if df.empty:
        raise ValueError("meta.csv contains no image records.")

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be 0 (NORMAL) or 1 (PNEUMONIA).")

    if not {"train", "val", "test"}.issubset(set(df["split"].unique())):
        raise ValueError("Dataset must contain train, val and test splits.")
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if cfg.get("smoke"):                   # tiny subset to test the pipeline quickly
        parts = {s: pd.concat([g.head(16 if s == "train" else 8)
                               for _, g in d.groupby("label")]).reset_index(drop=True)
                 for s, d in parts.items()}
    size, bs, nw = cfg["img_size"], cfg["batch_size"], cfg["num_workers"]
    train_ds = XrayDataset(parts["train"], root, build_transforms(size, cfg["aug"]))
    eval_tf = build_transforms(size, "none")
    val_ds = XrayDataset(parts["val"], root, eval_tf)
    test_ds = XrayDataset(parts["test"], root, eval_tf)
    counts = np.bincount(parts["train"]["label"].astype(int), minlength=2)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)
    return (_loader(train_ds, bs, True, nw, cfg["seed"], drop_last=True),
            _loader(val_ds, bs * 2, False, nw),
            _loader(test_ds, bs * 2, False, nw),
            weights)

def make_eval_loader(csv_path, root, img_size, batch_size=64, num_workers=2):
    """Loader for any dataset described by a CSV with columns: path,label."""
    df = pd.read_csv(csv_path)
    ds = XrayDataset(df, root, build_transforms(img_size, "none"))
    return _loader(ds, batch_size, False, num_workers)