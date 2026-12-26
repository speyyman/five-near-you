"""Compare embeddings, alone and averaged, on the same five folds.

Usage: compare.py <name> [<name> ...]
Each model is an SVR on standardised, length-normalised features. The blend is a plain average, so nothing is tuned on it.
"""
import sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from prepare import ROOT

OUT = ROOT / "out"
df = pd.read_csv(OUT / "photos.csv")
y, fold = df.Pawpularity.to_numpy(float), df.fold.to_numpy()


def features(name, split="photos"):
    X = np.load(OUT / f"{name}_{split}.npy")
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def fit(X, y, C):
    return make_pipeline(StandardScaler(), SVR(C=C, gamma="scale", cache_size=600)).fit(X, y)


def one(name, C, k):
    X = features(name)
    return fit(X[fold != k], y[fold != k], C).predict(X[fold == k])


def show(label, p):
    r = lambda i: np.sqrt(np.mean((y[i] - p[i]) ** 2))
    print(f"{label:28} RMSE {r(slice(None)):.3f} (folds {min(r(fold == k) for k in range(5)):.2f}-{max(r(fold == k) for k in range(5)):.2f})"
          f"  Spearman {spearmanr(p, y)[0]:.3f}", flush=True)
    return r(slice(None))


if __name__ == "__main__":
    names, best = sys.argv[1:], {}
    for n in names:
        for C in (3, 10, 30):
            p = np.zeros(len(y))
            for k, v in enumerate(Parallel(3)(delayed(one)(n, C, k) for k in range(5))):
                p[fold == k] = v
            e = show(f"{n} C={C}", p)
            if n not in best or e < best[n][0]:
                best[n] = (e, C, p)
    order = sorted(names, key=lambda n: best[n][0])
    for i in range(2, len(order) + 1):
        show(f"average of best {i}", np.mean([best[n][2] for n in order[:i]], 0))
    print("order:", [(n, best[n][1]) for n in order])
    pd.DataFrame({n: best[n][2] for n in order}).assign(Id=df.Id, y=y, fold=fold).to_csv(OUT / "compare_oof.csv", index=False)
