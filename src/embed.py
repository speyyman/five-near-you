"""Embed scored photos and listing covers with a frozen timm model.

Usage: embed.py <timm model> <name> [--batch 32] [--squash] [--splits photos listings]
--squash resizes the whole photo to a square instead of cropping its edges off.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, timm, torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
OK_LICENCES = {"apache-2.0", "mit", "bsd-3-clause"}


class Photos(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(ROOT / self.paths[i]).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch")
    ap.add_argument("name")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--squash", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["photos", "listings"])
    a = ap.parse_args()
    arch, name, batch = a.arch, a.name, a.batch
    licence = timm.get_pretrained_cfg(arch).license
    print(f"{arch}: licence {licence}")
    if licence not in OK_LICENCES:
        sys.exit("licence is not on the commercial-use list; check it by hand first")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"img_size": 224} if "dinov2" in arch else {}
    model = timm.create_model(arch, pretrained=True, num_classes=0, **kw).eval().to(dev)
    cfg = timm.data.resolve_model_data_config(model, args=kw)
    cfg["crop_pct"] = 1.0
    if a.squash:
        cfg["crop_mode"] = "squash"
    transform = timm.data.create_transform(**cfg, is_training=False)
    for split in a.splits:
        df = pd.read_csv(ROOT / f"out/{split}.csv")
        have = df.path.notna().to_numpy()
        loader = DataLoader(Photos(df.path[have].tolist(), transform), batch, num_workers=4)
        parts = []
        with torch.inference_mode(), torch.autocast(dev, enabled=dev == "cuda", dtype=torch.float16):
            for x in loader:
                parts.append(model(x.to(dev)).float().cpu().numpy())
        found = np.concatenate(parts)
        if not np.isfinite(found).all():
            sys.exit("non-finite embeddings: rerun without half precision")
        # Rows line up with the CSV; listings without a photo stay NaN.
        full = np.full((len(df), found.shape[1]), np.nan, np.float32)
        full[have] = found
        np.save(ROOT / f"out/{name}_{split}.npy", full)
        print(split, full.shape)


if __name__ == "__main__":
    main()
