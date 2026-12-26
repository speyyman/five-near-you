"""Match listing covers to scored photos, then test the model on those listings with held-out predictions.

Usage: overlap.py <embedding name>
"""
import sys
import numpy as np, pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from prepare import ROOT

name = sys.argv[1]
OUT = ROOT / "out"
ph, oof = pd.read_csv(OUT / "photos.csv"), pd.read_csv(OUT / f"oof_{name}.csv")
ls = pd.read_csv(OUT / f"listings_scored_{name}.csv")
X, L = np.load(OUT / f"{name}_photos.npy"), np.load(OUT / f"{name}_listings.npy")
rows = np.flatnonzero(ls.path.notna())
Xn, Ln = X / np.linalg.norm(X, axis=1, keepdims=True), L[rows] / np.linalg.norm(L[rows], axis=1, keepdims=True)
sim = Ln @ Xn.T
best, top = sim.argmax(1), sim.max(1)


def tiny(path):
    a = np.asarray(Image.open(ROOT / path).convert("L").resize((32, 32), Image.BILINEAR), float).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


cand = np.flatnonzero(top > .85)
corr = np.array([(tiny(ls.path[rows[i]]) * tiny(ph.path[best[i]])).mean() for i in cand])
print("pixel correlation of candidates:", np.histogram(corr, [-1, .5, .8, .9, .95, .98, 1.01])[0], "for edges -1 .5 .8 .9 .95 .98 1")
ok = cand[corr > .98]
m = ls.loc[rows[ok], ["PetID", "Type", "RescuerID", "state_name", "AdoptionSpeed", "path"]].copy()
m["photo"], m["actual"], m["heldout"] = ph.Id[best[ok]].values, ph.Pawpularity[best[ok]].values, oof.svr[best[ok]].values
m["sim"] = top[ok]
print(f"matched listings {len(m)}, distinct scored photos {m.photo.nunique()}, photo used by several listings {m.photo.duplicated(keep=False).sum()}")
m.to_csv(OUT / "matched.csv", index=False)
u = m.drop_duplicates("photo", keep=False)
print(f"\nmatched one-to-one: {len(u)}")
print(f"held-out prediction vs actual: Spearman {spearmanr(u.heldout, u.actual)[0]:.3f}, RMSE {np.sqrt(((u.heldout - u.actual) ** 2).mean()):.2f}, "
      f"guessing the average {u.actual.std():.2f}")
for c in ("actual", "heldout"):
    print(f"{c} score vs AdoptionSpeed: {spearmanr(u[c], u.AdoptionSpeed)[0]:+.3f}")
print(u.groupby("AdoptionSpeed").agg(n=("actual", "size"), actual=("actual", "mean"), median=("actual", "median"), heldout=("heldout", "mean")).round(1))
print(u.groupby("state_name").agg(n=("actual", "size"), actual=("actual", "mean"), heldout=("heldout", "mean")).query("n >= 20").round(1))

un = ls[ls.path.notna() & ~ls.PetID.isin(m.PetID)]
print(f"\nlistings with NO scored copy ({len(un)}): score vs AdoptionSpeed {spearmanr(un.score, un.AdoptionSpeed)[0]:+.3f}")
big = un[un.groupby("RescuerID").PetID.transform("size") >= 5]
w = big[["score", "AdoptionSpeed"]].rank() - big[["score", "AdoptionSpeed"]].rank().groupby(big.RescuerID).transform("mean")
print(f"same, comparing only pets of the same rescuer ({len(big)}): {w.corr().iloc[0, 1]:+.3f}")
r = un.drop_duplicates("RescuerID")
print(f"same, one listing per rescuer ({len(r)}): {spearmanr(r.score, r.AdoptionSpeed)[0]:+.3f}")

pick = m.sample(8, random_state=0)
sheet = Image.new("RGB", (8 * 200, 400), "white")
for i, (a, b) in enumerate(zip(pick.path, "data/raw/petfinder-pawpularity-score/train/" + pick.photo + ".jpg")):
    for j, q in enumerate((a, b)):
        im = Image.open(ROOT / q).convert("RGB"); im.thumbnail((196, 196)); sheet.paste(im, (i * 200, j * 200))
sheet.save(OUT / "match_check.jpg")
