"""Extract the needed files from the Kaggle archive and build out/photos.csv and out/listings.csv.

Usage: prepare.py [archive.zip]
"""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "out"


def wanted(name):
    p = Path(name)
    if p.suffix.lower() == ".csv":
        return True
    # Listings have several photos (PetID-1.jpg, PetID-2.jpg...); the first is the cover.
    # Scored photos have a plain 32-character hex id.
    if p.suffix.lower() not in (".jpg", ".jpeg"):
        return False
    return p.stem.endswith("-1") or "-" not in p.stem


def extract(archive):
    with zipfile.ZipFile(archive) as z:
        todo = [i for i in z.infolist() if not i.is_dir() and wanted(i.filename)
                and not ((RAW / i.filename).exists()
                         and (RAW / i.filename).stat().st_size == i.file_size)]
        print(f"extracting {len(todo)} files")
        for i in todo:
            z.extract(i, RAW)


def find_csv(column):
    hits = [p for p in RAW.rglob("train.csv") if column in pd.read_csv(p, nrows=0).columns]
    if len(hits) != 1:
        sys.exit(f"expected one train.csv with column {column}, found {hits}")
    return hits[0]


def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return np.packbits(a[:, 1:] > a[:, :-1]).view(np.uint64)[0]


def duplicate_groups(paths, max_bits=3):
    """Group near-identical photos so copies never straddle a train/test split."""
    h = np.array([dhash(p) for p in paths], dtype=np.uint64)
    parent = np.arange(len(h))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(h)):
        for j in np.flatnonzero(np.bitwise_count(h[i + 1:] ^ h[i]) <= max_bits) + i + 1:
            parent[root(j)] = root(i)
    return np.array([root(i) for i in range(len(h))])


def main():
    archives = [Path(sys.argv[1])] if len(sys.argv) > 1 else sorted((ROOT / "data/archive").glob("*.zip"))
    for a in archives:
        extract(a)
    OUT.mkdir(exist_ok=True)
    images = {p.stem: str(p.relative_to(ROOT)) for p in RAW.rglob("*.jp*g")}

    photos = pd.read_csv(find_csv("Pawpularity"))
    photos["path"] = photos["Id"].map(images)
    print(f"scored photos: {len(photos)}, image missing: {photos.path.isna().sum()}")
    photos = photos.dropna(subset=["path"]).reset_index(drop=True)
    photos["group"] = duplicate_groups([ROOT / p for p in photos.path])
    sizes = photos.group.value_counts()
    print(f"photos in duplicate groups: {sizes[sizes > 1].sum()}, largest group: {sizes.max()}")
    photos["fold"] = -1
    bins = pd.qcut(photos.Pawpularity, 10, labels=False, duplicates="drop")
    split = StratifiedGroupKFold(5, shuffle=True, random_state=0).split(photos, bins, photos.group)
    for k, (_, test) in enumerate(split):
        photos.loc[test, "fold"] = k
    photos.to_csv(OUT / "photos.csv", index=False)

    listings = pd.read_csv(find_csv("AdoptionSpeed"))
    states = pd.read_csv(next(RAW.rglob("StateLabels.csv"))).set_index("StateID").StateName
    listings["state_name"] = listings["State"].map(states)
    listings["path"] = (listings["PetID"] + "-1").map(images)
    print(f"listings: {len(listings)}, no cover photo: {listings.path.isna().sum()}, "
          f"unknown state: {listings.state_name.isna().sum()}")
    listings.to_csv(OUT / "listings.csv", index=False)


if __name__ == "__main__":
    main()
