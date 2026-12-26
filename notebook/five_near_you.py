# %% [markdown]
# # Five Near You: fair local sponsorship for rescue pets
#
# Some pets get far fewer looks than others. Five Near You lets vets and pet shops sponsor pets in their own state, **five at a time**, for RM 50 a month.
# A small photo model guesses how much attention each pet's photo will get, and every group gets a mix. The sponsor picks a budget, not a favourite.
#
# This notebook runs end to end:
# 1. Train the photo model and compare it with simple baselines, on held-out photos.
# 2. Look at where it goes wrong, and whether its score relates to adoption.
# 3. Test the grouping.
# 4. **Simulate** a month of sponsorship. No real sponsor or payment data exists.
# 5. Export the model as one 25 MB file that runs in the visitor's browser.
# 6. Compare the running cost per 1,000 visitors with the funds raised.
#
# Turn on a GPU and internet access (the pretrained model is downloaded).

# %%
import importlib.util, subprocess, sys
need = [m for m in ("timm", "onnx", "onnxscript", "onnxruntime") if importlib.util.find_spec(m) is None]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)

import os, time
from pathlib import Path
import numpy as np, pandas as pd, timm, torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch.utils.data import DataLoader, Dataset

DATA = Path(os.environ.get("PETFINDER_DATA", "/kaggle/input"))
WORK = Path(os.environ.get("PETFINDER_WORK", "/kaggle/working"))
pd.set_option("display.width", 200, "display.max_columns", 30)


def find_csv(name, column):
    hits = []
    for folder, sub, files in os.walk(DATA):
        sub[:] = [s for s in sub if not s.endswith("_images")]
        if name in files and column in pd.read_csv(Path(folder, name), nrows=0).columns:
            hits.append(Path(folder, name))
    assert hits, f"no {name} with column {column} under {DATA}"
    return sorted(hits)[0]


photo_csv, listing_csv = find_csv("train.csv", "Pawpularity"), find_csv("train.csv", "AdoptionSpeed")
photos, listings = pd.read_csv(photo_csv), pd.read_csv(listing_csv)
photos["path"] = [str(photo_csv.parent / "train" / f"{i}.jpg") for i in photos.Id]
covers = listing_csv.parents[1] / "train_images"
listings["path"] = [str(covers / f"{i}-1.jpg") for i in listings.PetID]
listings = listings[[os.path.exists(p) for p in listings.path]].reset_index(drop=True)
states = pd.read_csv(find_csv("StateLabels.csv", "StateID")).set_index("StateID").StateName
listings["state"] = listings.State.map(states)
assert listings.state.notna().all()
print(f"{len(photos):,} scored photos, {len(listings):,} listings with a cover photo, {listings.state.nunique()} states")

# %% [markdown]
# ## 1. The photo model
#
# The same photo sometimes appears more than once. Near-identical photos are kept in the same fold, so no copy of a test photo is seen in training.

# %%
def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return np.packbits(a[:, 1:] > a[:, :-1]).view(np.uint64)[0]


def bits(x):  # number of set bits in each 64-bit value
    return np.unpackbits(x.view(np.uint8).reshape(len(x), 8), axis=1).sum(1)


h, group = np.array([dhash(p) for p in photos.path], dtype=np.uint64), np.arange(len(photos))
for i in range(len(h) - 1):
    for j in np.flatnonzero(bits(h[i + 1:] ^ h[i]) <= 3) + i + 1:
        group[group == group[j]] = group[i]
y = photos.Pawpularity.to_numpy(float)
fold = np.zeros(len(y), int)
bands = pd.qcut(y, 10, labels=False, duplicates="drop")
for k, (_, test) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, bands, group)):
    fold[test] = k
sizes = np.bincount(group)
print("photos with a near-identical copy:", sizes[sizes > 1].sum())

# %% [markdown]
# Features come from DINOv2-small (Apache-2.0, so commercial use is allowed). It stays frozen; only a small scoring layer is trained.

# %%
ARCH = "vit_small_patch14_dinov2.lvd142m"
licence = timm.get_pretrained_cfg(ARCH).license
print(ARCH, "licence:", licence)
assert licence == "apache-2.0"
device = "cuda" if torch.cuda.is_available() else "cpu"
KW = {"img_size": 224}
net = timm.create_model(ARCH, pretrained=True, num_classes=0, **KW).eval().to(device)
cfg = timm.data.resolve_model_data_config(net, args=KW)
cfg["crop_pct"] = 1.0
transform = timm.data.create_transform(**cfg, is_training=False)


class Photos(Dataset):
    def __init__(self, paths): self.paths = list(paths)
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return transform(Image.open(self.paths[i]).convert("RGB"))


def embed(paths):
    out = []
    with torch.inference_mode(), torch.autocast(device, enabled=device == "cuda", dtype=torch.float16):
        for x in DataLoader(Photos(paths), 32, num_workers=min(4, os.cpu_count())):
            out.append(net(x.to(device)).float().cpu().numpy())
    X = np.concatenate(out).astype(np.float64)
    assert np.isfinite(X).all()
    return X / np.linalg.norm(X, axis=1, keepdims=True)


X, L = embed(photos.path), embed(listings.path)
print(X.shape, L.shape)

# %% [markdown]
# The support vector model (SVR) is the usual strong choice here, but it would ship a stored vector for every training photo.
# The random-features model holds learned weights only, is small, and is almost as accurate, so that is the one we ship.

# %%
def shipped_head():
    return make_pipeline(StandardScaler(), RBFSampler(gamma=.25 / X.shape[1], n_components=4096, random_state=0), Ridge(1))


flags = photos.drop(columns=["Id", "Pawpularity", "path"]).to_numpy(float)
models = {
    "guess the average": (flags, None),
    "photo flags (eyes, blur, ...)": (flags, lambda: make_pipeline(StandardScaler(), Ridge(1))),
    "DINOv2-small + ridge": (X, lambda: make_pipeline(StandardScaler(), Ridge(1000))),
    "DINOv2-small + SVR": (X, lambda: make_pipeline(StandardScaler(), SVR(C=10))),
    "DINOv2-small + random features (shipped)": (X, shipped_head),
}
held, rows = {}, []
for name, (F, make) in models.items():
    p = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        p[te] = y[tr].mean() if make is None else make().fit(F[tr], y[tr]).predict(F[te])
    held[name] = p
    rows.append(dict(model=name, RMSE=np.sqrt(((p - y) ** 2).mean()), rank_correlation=np.nan if make is None else spearmanr(p, y)[0]))
print(pd.DataFrame(rows).set_index("model").round(3).to_string())
p = held["DINOv2-small + random features (shipped)"]

# %% [markdown]
# ## 2. Where it goes wrong

# %%
print("Average prediction by actual score")
print(pd.DataFrame(dict(actual=pd.cut(y, [0, 20, 40, 60, 80, 100]), prediction=p, error=abs(p - y))).groupby("actual", observed=True)
      .agg(photos=("prediction", "size"), prediction=("prediction", "mean"), typical_miss=("error", "mean")).round(1).to_string())
a, b = np.random.default_rng(0).integers(0, len(y), (2, 200_000))
ok = y[a] != y[b]
print(f"\nGiven two photos, it picks the higher-scoring one {((p[a] > p[b]) == (y[a] > y[b]))[ok].mean():.0%} of the time (a coin flip gets 50%).")

# %% [markdown]
# The model is weak on single photos. It pulls everything towards the middle and misses the very popular ones.
# So we do **not** use it to price a pet, rank pets in public or judge one. It only helps mix pets into similar groups, where a wrong guess costs little.
#
# Does the score relate to adoption? This is an association in past listings, not proof that a photo causes adoption.

# %%
final = shipped_head().fit(X, y)
listings["score"] = np.clip(final.predict(L), 1, 100)
listings["fifth"] = pd.qcut(listings.score, 5, labels=["lowest", "2", "3", "4", "highest"])
print("Share not adopted after 100 days, by predicted attention:")
print(listings.groupby("fifth", observed=True).AdoptionSpeed.apply(lambda v: f"{(v == 4).mean():.1%}").to_string())
for t, d in listings.groupby("Type"):
    print({1: "dogs", 2: "cats"}[t], "rank correlation with time to adoption:", round(spearmanr(d.score, d.AdoptionSpeed)[0], 3))

# %% [markdown]
# ## 3. Does mixing make groups fairer?
#
# We form groups from held-out predictions, then check them against the photos' **actual** scores. A smaller spread means groups are more alike.

# %%
def mixed_groups(score, size, rng):
    """Sort by score, cut into bands, and give each group one pet from every band."""
    k = len(score) // size
    keep = rng.permutation(len(score))[:k * size]
    order = keep[np.argsort(-score[keep])].reshape(size, k)
    return np.stack([rng.permutation(band) for band in order], 1)


rng, rows = np.random.default_rng(0), []
for size in (5, 10, 20):
    r = {"random": [], "mixed by model": []}
    for _ in range(100):
        r["random"].append(y[mixed_groups(rng.random(len(y)), size, rng)].mean(1).std())
        r["mixed by model"].append(y[mixed_groups(p, size, rng)].mean(1).std())
    rows.append({"group size": size, **{k: np.mean(v) for k, v in r.items()}})
t = pd.DataFrame(rows).set_index("group size")
t["reduction"] = 1 - t["mixed by model"] / t["random"]
print(t.assign(reduction=t.reduction.map("{:.0%}".format)).round(2).to_string())

# %% [markdown]
# ## 4. A simulated month of sponsorship
#
# **Every number here is simulated.** The pets per state and predicted scores come from the data. The sponsors, budgets and tastes are assumptions, listed in the code.
#
# - **Open choice:** each sponsor picks single pets in their state and tends to pick the eye-catching ones.
# - **Five Near You:** groups of five in the sponsor's state. Pets left over, and states with too few pets, form a shared pool.

# %%
MONTHS = 12        # treat the listings as 12 months of supply
BUDGET = 150       # assumed median monthly budget, RM
SPREAD = 0.8       # assumed spread of budgets (lognormal)
NOISE = 17         # real attention differs from the prediction by about this much
PER_PET, SIZE = 10, 5

share = listings.state.value_counts(normalize=True)
low, small = listings.score.quantile(.2), ~listings.state.isin(share.index[:4])
S, V = listings.score.to_numpy(), listings.state.to_numpy()
LOW, SMALL, RESCUER = (listings.score < low).to_numpy(), small.to_numpy(), listings.RescuerID.to_numpy()


def month(n_sponsors, plan, rng, taste=1.0):
    pets = rng.choice(len(listings), len(listings) // MONTHS, replace=False)
    budgets, homes = rng.lognormal(np.log(BUDGET), SPREAD, n_sponsors), rng.choice(share.index, n_sponsors, p=share.values)
    funded, payers = [], 0
    if plan == "open choice":
        z = S[pets] + rng.normal(0, NOISE, len(pets))
        w, free = np.exp(taste * (z - z.mean()) / z.std()), np.ones(len(pets), bool)
        for b, s in zip(budgets, homes):
            i = np.flatnonzero(free & (V[pets] == s))
            n = min(int(b // PER_PET), len(i))
            if n:
                got = rng.choice(i, n, replace=False, p=w[i] / w[i].sum())
                free[got] = False; funded += list(pets[got]); payers += 1
    else:
        local, spare = {}, []
        for s in np.unique(V[pets]):
            q = rng.permutation(pets[V[pets] == s]); keep = len(q) // SIZE * SIZE
            local[s] = list(q[mixed_groups(S[q[:keep]], SIZE, rng)]) if keep else []
            spare += list(q[keep:])
        spare = np.array(spare)
        pool = list(spare[mixed_groups(S[spare], SIZE, rng)]) if len(spare) >= SIZE else []
        for b, s in zip(budgets, homes):
            paid = 0
            for _ in range(int(b // (PER_PET * SIZE))):
                src = local.get(s) or pool
                if not src: break
                funded += list(src.pop()); paid = 1
            payers += paid
    f = np.array(funded, int); on = np.isin(pets, f)
    return dict(raised=len(f) * PER_PET, payers=payers, rescuers=len(set(RESCUER[f])), all_pets=on.mean(),
                overlooked=on[LOW[pets]].mean(), small_states=on[SMALL[pets]].mean())


def average(n, plan, reps=200, **kw):
    rng = np.random.default_rng(1)
    return pd.DataFrame([month(n, plan, rng, **kw) for _ in range(reps)]).mean()


rows = [dict(sponsors=n, plan=plan, **average(n, plan)) for n in (20, 60, 150) for plan in ("open choice", "five near you")]
t = pd.DataFrame(rows).set_index(["sponsors", "plan"])
for c in ("all_pets", "overlooked", "small_states"): t[c] = t[c].map("{:.1%}".format)
print("SIMULATED. Funds in RM a month; percentages are pets funded. 'Overlooked' is the lowest fifth by predicted attention.")
print(t.drop(columns="rescuers").round(0).to_string())
print("\nSIMULATED. Overlooked pets funded with 60 sponsors under open choice, by how strongly sponsors favour eye-catching pets:")
print({taste: f"{average(60, 'open choice', taste=taste).overlooked:.1%}" for taste in (0, .5, 1, 2)})

# %% [markdown]
# Two cautions. With few sponsors, open choice raises more money, because leftover budget below RM 50 goes unspent in groups.
# And the fairness gain comes mainly from grouping itself; the model's part is making groups alike.
#
# ## 5. A model that runs in the visitor's browser
#
# The network and the scoring layer are joined into one file, then shrunk to 8-bit weights. The check uses a scorer that never saw the test photos.

# %%
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

timm.layers.set_exportable(True)


class Scorer(torch.nn.Module):
    """Input: 224x224 RGB pixels 0-255. Output: predicted attention, 1-100."""
    def __init__(self, head):
        super().__init__()
        sc, rf, ri = (s for _, s in head.steps)
        self.net = timm.create_model(ARCH, pretrained=True, num_classes=0, **KW)
        self.eval()
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        for n, v in dict(mean=t(cfg["mean"]) * 255, std=t(cfg["std"]) * 255, mu=t(sc.mean_), sd=t(sc.scale_), W=t(rf.random_weights_),
                         b=t(rf.random_offset_), coef=t(ri.coef_ * np.sqrt(2 / 4096)).reshape(-1, 1), c0=t(ri.intercept_)).items():
            self.register_buffer(n, v)

    def forward(self, rgb):
        e = self.net(((rgb - self.mean) / self.std).permute(0, 3, 1, 2))
        e = (e / e.norm(dim=1, keepdim=True) - self.mu) / self.sd
        return (torch.cos(e @ self.W + self.b) @ self.coef + self.c0).clamp(1, 100).squeeze(1)


def pixels(path):
    im = Image.open(path).convert("RGB"); m = min(im.size)
    im = im.resize([224 if v == m else int(224 * v / m) for v in im.size], Image.BICUBIC)
    l, t = (round((v - 224) / 2) for v in im.size)
    return np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32)[None]


def export(head, stem):
    full, small = WORK / f"{stem}_full.onnx", WORK / f"{stem}.onnx"
    torch.onnx.export(Scorer(head), (torch.zeros(1, 224, 224, 3),), str(full), input_names=["rgb"], output_names=["score"],
                      opset_version=18, dynamo=True, external_data=False)
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"])
    full.unlink()
    return small


test = np.flatnonzero(fold == 0)[:400]
head0 = shipped_head().fit(X[fold != 0], y[fold != 0])
f = export(head0, "check")
session = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
t0 = time.time()
small = np.array([session.run(None, {"rgb": pixels(photos.path[i])})[0][0] for i in test])
ms = (time.time() - t0) / len(test) * 1000
rmse = lambda q: np.sqrt(((q - y[test]) ** 2).mean())
full_p = np.clip(head0.predict(X[test]), 1, 100)
print(f"{len(test)} held-out photos: RMSE {rmse(full_p):.2f} before export, {rmse(small):.2f} in the browser file; average gap {abs(small - full_p).mean():.2f} points; {ms:.0f} ms a photo on this CPU")
f.unlink()
shipped = export(final, "attention_int8")
MB = shipped.stat().st_size / 1e6
print(f"{shipped.name}: {MB:.1f} MB")

# %% [markdown]
# ## 6. Cost per 1,000 visitors against funds raised
#
# The site is a set of static files and the model runs on the visitor's device, so there is no model server to pay for.
# The larger cost is moving money. Fees are Stripe Malaysia's published prices, read on 26 December 2026: 3% + RM 1.00 per payment in;
# for payouts, RM 6.00 per account paid that month, 0.25% of the amount and RM 1.50 per payout.
#
# Paying each rescuer would lose most of the money to payout fees, so Five Near You pays **partner clinics** for the care instead.
# A clinic is never paid from its own sponsorship.
#
# How many visitors become sponsors is unknown, so three guesses are shown. We compare two ways to pay out:
# - **to each rescuer** separately every month;
# - **through partner clinics** that provide the care, assumed here to be one per state.

# %%
PAGE_MB, RUNTIME_MB, RESCUERS = 0.9, 11.4, .10   # page with photos; browser runtime; assumed share of visitors who add a pet
transfer = (1000 * PAGE_MB + 1000 * RESCUERS * (MB + RUNTIME_MB)) / 1000
print(f"Data served per 1,000 visitors: about {transfer:.1f} GB; {(PAGE_MB + RUNTIME_MB + MB):.0f} GB if every visitor also loads the model")
rows = []
for rate in (.01, .02, .06):
    m = average(round(1000 * rate), "five near you")
    fee_in = .03 * m.raised + 1 * m.payers
    out = lambda accounts: accounts * 7.5 + .0025 * m.raised
    rows.append({"visitors who sponsor": f"{rate:.0%}", "raised": m.raised, "payment fees": fee_in, "rescuers paid": m.rescuers,
                 "payout fees, each rescuer": out(m.rescuers), "kept, each rescuer": f"{1 - (fee_in + out(m.rescuers)) / m.raised:.0%}",
                 "payout fees, 14 clinics": out(14), "kept, 14 clinics": f"{1 - (fee_in + out(14)) / m.raised:.0%}"})
print("SIMULATED. RM per 1,000 visitors in a month.")
print(pd.DataFrame(rows).set_index("visitors who sponsor").round(0).T.to_string())

# %% [markdown]
# ## What this does not show
# - No sponsor has used it. Budgets, tastes and the share of visitors who sponsor are assumptions.
# - The photo score is a rough guess, and its link to adoption is an association.
# - The listings are old and mostly from Selangor and Kuala Lumpur, so results for small states rest on few pets.
# - A real service needs sponsor checks, rescuer checks and limits on a server. The demo's own limits run only in the page.
