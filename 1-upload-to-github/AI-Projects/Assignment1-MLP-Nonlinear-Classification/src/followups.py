"""Two follow-up experiments, added after the submission.

1. At the same share of answered points, does ensemble disagreement beat one network's own confidence?
2. Does adding the distance from the centre as a third input close the class 0 region?

Needs train.csv in data/ (or set A1_DATA).
"""
import json

import numpy as np
import torch
from sklearn.model_selection import train_test_split

import mlp
from style import plt

torch.set_num_threads(1)
MEMBERS, SPLITS, SEEDS = 10, 5, 20
SHARES = (0.99, 0.97, 0.95, 0.90)          # share of held-out points answered
BOX = (-12.0, 12.0, -10.0, 10.0)


def fit(x, y, seed, features):
    xtr, xv, ytr, yv = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-8

    def prep(points):
        z = (points - mu) / sd
        if features == "radius":
            z = np.c_[z, np.sqrt((z ** 2).sum(1))]
        return z.astype(np.float32)

    torch.manual_seed(seed)
    model = mlp.MLP(inputs=3 if features == "radius" else 2)
    hist = mlp.train(model, prep(xtr), ytr, prep(xv), yv)
    return (lambda points: mlp.proba(model, prep(points))), hist


def kept_accuracy(correct, doubt, share):
    """Accuracy on the `share` of points with the least doubt."""
    keep = np.argsort(doubt, kind="stable")[: int(round(share * len(doubt)))]
    return float(correct[keep].mean())


def selective(x, y):
    methods = ("one network's confidence", "ensemble disagreement", "ensemble average confidence")
    acc = {m: [] for m in methods}
    for split in range(SPLITS):
        xr, xt, yr, yt = train_test_split(x, y, test_size=0.2, random_state=100 + split, stratify=y)
        p = np.array([fit(xr, yr, s, "raw")[0](xt) for s in range(MEMBERS)])
        mean = p.mean(0)
        votes = (p > 0.5).mean(0)
        # (prediction, doubt) for each method; ties in the vote are broken by nothing else
        rows = {methods[0]: (p[0] > 0.5, -np.abs(p[0] - 0.5)),
                methods[1]: (votes > 0.5, -np.abs(votes - 0.5)),
                methods[2]: (mean > 0.5, -np.abs(mean - 0.5))}
        for name, (pred, doubt) in rows.items():
            correct = pred == yt
            acc[name].append([kept_accuracy(correct, doubt, s) for s in SHARES])
    return {m: dict(zip(map(str, SHARES), np.mean(v, 0).round(4).tolist())) for m, v in acc.items()}


def boundary(x, y):
    gx, gy = np.meshgrid(np.linspace(BOX[0], BOX[1], 241), np.linspace(BOX[2], BOX[3], 201))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    out, maps = {}, {}
    for features in ("raw", "radius"):
        best, closed, far_zero, share = [], 0, 0, np.zeros(gx.shape)
        for seed in range(SEEDS):
            predict, hist = fit(x, y, seed, features)
            zero = (predict(grid) < 0.5).reshape(gx.shape)
            edge = zero[0].any() or zero[-1].any() or zero[:, 0].any() or zero[:, -1].any()
            closed += int(not edge)
            far_zero += int(predict(np.array([[-8.0, 0.5]], np.float32))[0] < 0.5)
            best.append(hist["best"])
            share += zero / SEEDS
        maps[features] = share
        out[features] = {"best_mean": float(np.mean(best)), "best_sd": float(np.std(best, ddof=1)),
                         "closed_runs": closed, "class0_at_minus8_runs": far_zero, "runs": SEEDS}
    return out, maps, (gx, gy)


def main():
    x, y, _ = mlp.load()
    sel = selective(x, y)
    bnd, maps, (gx, gy) = boundary(x, y)
    out = {"members": MEMBERS, "splits": SPLITS, "selective": sel, "boundary": bnd}
    (mlp.ROOT / "results/followups.json").write_text(json.dumps(out, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, title in zip(axes, ("raw", "radius"), ("Two inputs (x1, x2)", "With distance from centre added")):
        im = ax.imshow(maps[key], extent=BOX, origin="lower", vmin=0, vmax=1, cmap="Blues")
        ax.set_title(f"{title}\nclosed in {bnd[key]['closed_runs']} of {SEEDS} runs")
        ax.set_xlabel("x1")
        ax.set_aspect("equal")
    axes[0].set_ylabel("x2")
    fig.suptitle(f"Share of {SEEDS} runs that predict class 0")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(mlp.ROOT / "figures/followup_boundary.png", dpi=150)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
