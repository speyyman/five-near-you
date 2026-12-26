"""Five-fold check of how well the score can be predicted.

Usage: validate.py flags | validate.py <embedding name>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

ROOT = Path(__file__).resolve().parents[1]
NOT_FLAGS = {"Id", "Pawpularity", "path", "group", "fold"}


def report(label, y, pred, fold):
    rmse = np.sqrt(np.mean((y - pred) ** 2))
    per = [np.sqrt(np.mean((y[fold == k] - pred[fold == k]) ** 2)) for k in np.unique(fold)]
    line = f"{label:8} RMSE {rmse:6.3f} (folds {min(per):.2f}-{max(per):.2f})"
    if label != "mean":
        order = np.argsort(pred)
        n = len(y) // 5
        line += (f"  Spearman {spearmanr(y, pred)[0]:.3f}"
                 f"  actual score, bottom/top predicted fifth {y[order[:n]].mean():.1f}/{y[order[-n:]].mean():.1f}")
    print(line)


def main():
    name = sys.argv[1]
    df = pd.read_csv(ROOT / "out/photos.csv")
    y, fold = df.Pawpularity.to_numpy(float), df.fold.to_numpy()
    if name == "flags":
        X = df[[c for c in df if c not in NOT_FLAGS]].to_numpy(float)
    else:
        X = np.load(ROOT / f"out/{name}_photos.npy")
    models = {
        "mean": None,
        "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 6, 13))),
        "svr": lambda: make_pipeline(StandardScaler(), SVR(C=10, gamma="scale")),
    }
    keep = df[["Id", "Pawpularity", "fold"]].copy()
    for label, make in models.items():
        pred = np.zeros(len(y))
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            pred[te] = y[tr].mean() if make is None else make().fit(X[tr], y[tr]).predict(X[te])
        report(label, y, pred, fold)
        keep[label] = pred
    keep.to_csv(ROOT / f"out/oof_{name}.csv", index=False)


if __name__ == "__main__":
    main()
