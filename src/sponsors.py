"""Simulate one month of sponsorship by vets and pet shops. SIMULATED: no real sponsor or payment data exists.

Usage: sponsors.py

Real inputs: number of listings per state, predicted attention score per listing (out/listings_scored_dinov2s.csv).
Assumed inputs (all in ASSUME or the scenario loops): how many listings are open in a month, how many sponsors there are,
what they can spend, what a month of support costs, and how strongly people prefer appealing pets.
"""
import numpy as np, pandas as pd
from prepare import ROOT

ASSUME = dict(
    months=12,           # the dataset's listings are treated as this many months of supply
    median_budget=150,   # RM a month, median sponsor
    budget_sigma=0.8,    # lognormal spread: about 1 in 6 sponsors above RM 330, 1 in 6 below RM 67
    attention_noise=17,  # real attention differs from the prediction by about this much (held-out error)
    taste=1.0,           # open choice: a pet one SD more eye-catching is e^taste times as likely to be picked
)
SPONSORS = {"few (20)": 20, "some (60)": 60, "many (150)": 150}
REPS = 300

d = pd.read_csv(ROOT / "out/listings_scored_dinov2s.csv", usecols=["PetID", "state_name", "score"]).dropna()
low, high = d.score.quantile([.2, .8])
share = d.state_name.value_counts(normalize=True)


def month(rng, n_sponsors):
    pets = d.sample(len(d) // ASSUME["months"], random_state=rng.integers(1 << 31)).reset_index(drop=True)
    budget = rng.lognormal(np.log(ASSUME["median_budget"]), ASSUME["budget_sigma"], n_sponsors)
    return pets, budget, rng.choice(share.index, n_sponsors, p=share.values)


def open_choice(rng, pets, budget, home, price):
    """Each sponsor pays for single pets in their own state, favouring eye-catching ones."""
    a = pets.score + rng.normal(0, ASSUME["attention_noise"], len(pets))
    w = np.exp(ASSUME["taste"] * (a - a.mean()) / a.std()).to_numpy()
    funded, spent = np.zeros(len(pets), bool), 0.0
    state = pets.state_name.to_numpy()
    for b, s in zip(budget, home):
        free = np.flatnonzero((state == s) & ~funded)
        n = min(int(b // price), len(free))
        if n:
            funded[rng.choice(free, n, replace=False, p=w[free] / w[free].sum())] = True
            spent += n * price
    return funded, spent


def groups(rng, pets, budget, home, price, size, pool):
    """Balanced local groups at one flat price; the money is split equally. With pool, pets left over and small states form shared groups."""
    owner, spare = {}, []
    def make(idx):
        idx = idx[np.argsort(-pets.score.to_numpy()[idx])]
        k = len(idx) // size
        out = [[] for _ in range(k)]
        for s in range(0, k * size, k):
            for g, i in zip(rng.permutation(k), idx[s:s + k]):
                out[g].append(i)
        return out
    for s, q in pets.groupby("state_name"):
        idx = rng.permutation(q.index.to_numpy())
        keep = len(idx) // size * size
        owner[s] = make(idx[:keep]) if keep else []
        spare += list(idx[keep:])
    shared = make(np.array(spare)) if pool and len(spare) >= size else []
    funded, spent = np.zeros(len(pets), bool), 0.0
    for b, s in zip(budget, home):
        for _ in range(int(b // (price * size))):
            src = owner.get(s) or shared
            if not src:
                break
            funded[src.pop()] = True
            spent += price * size
    return funded, spent


def summary(pets, funded, spent, budget):
    small = ~pets.state_name.isin(share.index[:4])
    f = lambda mask: funded[mask.to_numpy()].mean()
    return dict(spent=spent, used=spent / budget.sum(), pets=funded.sum(), all=funded.mean(),
                overlooked=f(pets.score < low), appealing=f(pets.score > high), small_states=f(small))


def run(label, fn, n):
    rng = np.random.default_rng(1)
    r = []
    for _ in range(REPS):
        p, b, h = month(rng, n)
        r.append(summary(p, *fn(rng, p, b, h), b))
    return dict(plan=label, **pd.DataFrame(r).mean())


def table(rows, title):
    t = pd.DataFrame(rows).set_index("plan")
    for c in ("used", "all", "overlooked", "appealing", "small_states"):
        t[c] = (100 * t[c]).round(1)
    print(f"\n{title}\n{t.round(0).assign(**{c: t[c] for c in ('used', 'all', 'overlooked', 'appealing', 'small_states')}).to_string()}")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print("SIMULATED one month. Percent columns: budget used, pets funded, funded among the lowest and highest predicted fifth, funded outside the four largest states.")
    print("Assumptions:", ASSUME)
    for name, n in SPONSORS.items():
        rows = [run("single pets, open choice, RM 10", lambda *a: open_choice(*a, 10), n)]
        for size in (5, 10, 20):
            for pool in (False, True):
                rows.append(run(f"groups of {size}, RM {10 * size}{', shared pool' if pool else ''}", lambda *a: groups(*a, 10, size, pool), n))
        table(rows, f"{name} sponsors, RM 10 per pet")
    rows = [run(f"RM {p} per pet = RM {10 * p} a group", lambda *a: groups(*a, p, 10, True), 60) for p in (5, 8, 10, 15, 20, 30)]
    table(rows, "price test: groups of 10, shared pool, 60 sponsors")
    rows = []
    for taste in (0, .5, 1, 2):
        ASSUME["taste"] = taste
        rows.append(run(f"open choice, taste {taste}", lambda *a: open_choice(*a, 10), 60))
    table(rows, "how much the comparison depends on the assumed preference for appealing pets, 60 sponsors")
