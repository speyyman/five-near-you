"""Find a scoring head that holds only learned weights (an SVR would ship one stored vector per training photo).

Usage: head.py <embedding name>
"""
import sys
import numpy as np
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from compare import features, show, y, fold

X = features(sys.argv[1]).astype(np.float64)
g = 1 / X.shape[1]


def oof(make):
    p = np.zeros(len(y))
    for k in range(5):
        m = make().fit(X[fold != k], y[fold != k])
        p[fold == k] = m.predict(X[fold == k])
    return p


for a in (300, 1000, 3000, 10000):
    show(f"ridge a={a}", oof(lambda: make_pipeline(StandardScaler(), Ridge(a))))
for n in (1024, 4096):
    for scale in (.25, .5, 1):
        for a in (1, 3, 10):
            show(f"fourier n={n} g={scale} a={a}", oof(lambda: make_pipeline(
                StandardScaler(), RBFSampler(gamma=g * scale, n_components=n, random_state=0), Ridge(a))))
