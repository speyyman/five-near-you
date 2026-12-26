"""Is the photo score good enough for sponsor prices, and does it carry over to the listings?

Usage: analyse.py <embedding name>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from prepare import ROOT, dhash

name = sys.argv[1]
OUT = ROOT / "out"
oof, photos = pd.read_csv(OUT / f"oof_{name}.csv"), pd.read_csv(OUT / "photos.csv")
y, p = oof.Pawpularity.to_numpy(float), oof.svr.to_numpy()
print(f"R2 {1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum():.3f}  calibration slope {np.polyfit(p, y, 1)[0]:.2f}")

print("\nThree price tiers by predicted score (held-out photos)")
tier = pd.qcut(p, [0, .5, .85, 1], labels=["standard", "plus", "top"])
print(oof.assign(tier=tier, pred=p).groupby("tier", observed=True).agg(
    n=("pred", "size"), predicted=("pred", "mean"), actual=("Pawpularity", "mean"), sd=("Pawpularity", "std")).round(1))
a, b = np.random.default_rng(0).integers(0, len(y), (2, 200000))
ok = y[a] != y[b]
print(f"picks the higher-scoring of two photos: {((p[a] > p[b]) == (y[a] > y[b]))[ok].mean():.3f}")
rng = np.random.default_rng(1)
for n in (1, 5, 10, 20):
    i = rng.integers(0, len(y), (20000, n))
    print(f"bundle of {n:2}: typical error in average score {np.sqrt(((y[i].mean(1) - p[i].mean(1)) ** 2).mean()):.1f}")
print("\nBy actual score: mean prediction")
print(oof.assign(pred=p, band=pd.cut(y, [0, 20, 40, 60, 80, 99, 100])).groupby("band", observed=True).pred.agg(["size", "mean"]).round(1))
g = photos.groupby("group").Pawpularity.agg(["size", "max", "min"])
d = g[g["size"] == 2]
print(f"\nsame photo scored twice ({len(d)} pairs): mean gap {(d['max'] - d['min']).mean():.1f}, median {(d['max'] - d['min']).median():.1f}")

X, L = np.load(OUT / f"{name}_photos.npy"), np.load(OUT / f"{name}_listings.npy")
ls = pd.read_csv(OUT / "listings.csv")
has = ls.path.notna().to_numpy()
model = make_pipeline(StandardScaler(), SVR(C=10, gamma="scale")).fit(X, y)
ls["score"] = np.nan
ls.loc[has, "score"] = model.predict(L[has])
ls.to_csv(OUT / f"listings_scored_{name}.csv", index=False)

h1 = np.array([dhash(ROOT / q) for q in photos.path], dtype=np.uint64)
h2 = np.array([dhash(ROOT / q) for q in ls.path[has]], dtype=np.uint64)
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
Ln = L[has] / np.linalg.norm(L[has], axis=1, keepdims=True)
sim = Ln @ Xn.T
best = sim.argmax(1)
bits = np.bitwise_count(h2 ^ h1[best])
print(f"\nlisting covers also among scored photos: {((bits <= 6) & (sim.max(1) > .9)).sum()} "
      f"(similarity > .95: {(sim.max(1) > .95).sum()})")
near = (bits <= 6) & (sim.max(1) > .9)
if near.any():
    print("indices for a visual check:", [(ls.path[has].iloc[i], photos.path[best[i]]) for i in np.flatnonzero(near)[:4]])

s = ls[has].copy()
print(f"\nlisting scores: mean {s.score.mean():.1f} sd {s.score.std():.1f}; scored photos, held-out: mean {p.mean():.1f} sd {p.std():.1f}")
print("AdoptionSpeed: 0 = same day ... 4 = not adopted after 100 days")
print(s.groupby("AdoptionSpeed").score.agg(["size", "mean"]).round(2))
for t, q in s.groupby("Type"):
    r = spearmanr(q.score, q.AdoptionSpeed)
    C = np.column_stack([np.ones(len(q))] + [rankdata(q[c]) for c in ("Age", "PhotoAmt", "Quantity", "Fee")])
    res = [v - C @ np.linalg.lstsq(C, v, rcond=None)[0] for v in (rankdata(q.score), rankdata(q.AdoptionSpeed))]
    print(f"{'dogs' if t == 1 else 'cats'}: Spearman {r[0]:+.3f} (p {r[1]:.1g}); allowing for age, photos, quantity, fee {np.corrcoef(*res)[0, 1]:+.3f}")
s["q"] = pd.qcut(s.score, 5, labels=False)
print("share not adopted after 100 days, by predicted-score fifth:", s.groupby("q").AdoptionSpeed.apply(lambda v: round((v == 4).mean(), 3)).tolist())
print("\nBy state")
print(s.groupby("state_name").score.agg(["size", "mean", "std"]).query("size >= 80").sort_values("size", ascending=False).round(1))
