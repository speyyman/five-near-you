"""Group real listings within each state and compare ways of forming groups, using actual scores as the truth.

Usage: bundles.py [<name> ...]   with names, uses the average of those columns of out/compare_oof.csv instead of matched.csv's scores
Uses listings whose cover is also a scored photo (out/matched.csv); predictions are held out.
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from prepare import ROOT

m = pd.read_csv(ROOT / "out/matched.csv").drop_duplicates("photo", keep=False).reset_index(drop=True)
if sys.argv[1:]:
    oof = pd.read_csv(ROOT / "out/compare_oof.csv").set_index("Id")
    m["heldout"] = oof.loc[m.photo, sys.argv[1:]].mean(axis=1).to_numpy()
print(f"held-out on matched listings: RMSE {np.sqrt(((m.heldout - m.actual) ** 2).mean()):.2f}, Spearman {spearmanr(m.heldout, m.actual)[0]:.3f}")
pd.set_option("display.width", 200, "display.max_columns", 20)
rng = np.random.default_rng(0)


def random_groups(p, k):
    return rng.permutation(np.arange(len(p)) % k)


def balanced_groups(p, k):
    """Sort by predicted score, cut into blocks of k, and give each group one pet from each block."""
    g = np.empty(len(p), int)
    order = np.argsort(-(p + rng.normal(0, 1e-6, len(p))))
    for s in range(0, len(p), k):
        block = order[s:s + k]
        g[block] = rng.permutation(k)[:len(block)]
    return g


def sorted_groups(p, k):
    g = np.empty(len(p), int)
    g[np.argsort(-p)] = np.arange(len(p)) * k // len(p)
    return g


rows = []
for state, d in m.groupby("state_name"):
    p, y = d.heldout.to_numpy(), d.actual.to_numpy(float)
    for size in (5, 10, 20):
        k = len(d) // size
        if k < 2:
            continue
        for how, make in (("random", random_groups), ("balanced", balanced_groups), ("sorted", sorted_groups)):
            for rep in range(200):
                g = make(p, k)
                n = np.bincount(g, minlength=k)
                P, Y = np.bincount(g, p, k) / n, np.bincount(g, y, k) / n
                rows.append((state, size, how, k, ((Y - y.mean()) ** 2).mean(), ((Y - P) ** 2).mean(),
                             (np.bincount(g, p < np.quantile(p, .2), k) > 0).mean()))
r = pd.DataFrame(rows, columns=["state", "size", "how", "groups", "var", "err", "has_low"])
w = r.groupby(["size", "how"])[["var", "err", "has_low"]].apply(
    lambda q: pd.Series({c: np.average(q[c], weights=r.loc[q.index, "groups"]) for c in q}))
w["spread between groups"] = np.sqrt(w["var"])
w["typical price error"] = np.sqrt(w["err"])
w["groups with an overlooked pet"] = w["has_low"]
print(f"{len(m)} listings, {r.state.nunique()} states with enough for at least two groups of 5")
print(w[["spread between groups", "typical price error", "groups with an overlooked pet"]].round(2))
print("\ngroups of 10 by state, balanced")
q = r[(r["size"] == 10) & (r.how == "balanced")].groupby("state").agg(groups=("groups", "first"), err=("err", "mean"))
print(q.assign(err=np.sqrt(q.err)).round(1).sort_values("groups", ascending=False))
