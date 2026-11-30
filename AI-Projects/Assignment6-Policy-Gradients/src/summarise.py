"""Numbers derived from results/cartpole.json."""
import json

import numpy as np

import submitted

ROOT = submitted.ROOT
CART = json.loads((ROOT / "results/cartpole.json").read_text())


def of(variant, key="last50"):
    return np.array([r[key] for r in CART["runs"] if r["variant"] == variant])


def stats(variant):
    x = of(variant)
    return {"n": len(x), "mean": float(x.mean()), "se": float(x.std(ddof=1) / len(x) ** .5), "median": float(np.median(x)),
            "min": float(x.min()), "max": float(x.max()), "at_least_400": float(np.mean(x >= 400)),
            "greedy": float(of(variant, "greedy").mean())}


def five_seed_orderings(draws=100_000):
    """How often a random choice of 5 of the 50 seeds per variant gives baseline > to-go > total."""
    rng = np.random.default_rng(0)
    pick = {v: of(v)[np.argsort(rng.random((draws, 50)), axis=1)[:, :5]] for v in ("total", "to-go", "baseline")}
    out = {}
    for name, f in (("mean", np.mean), ("worst", np.min)):
        a, b, c = (f(pick[v], axis=1) for v in ("baseline", "to-go", "total"))
        out[name] = float(np.mean((a > b) & (b > c)))
    out["range"] = {v: np.percentile(pick[v].mean(axis=1), [2.5, 97.5]).tolist() for v in pick}
    return out
