""""Don't know" option: abstain when networks disagree or a point is far from the training data.

Needs train.csv in data/ (or set A1_DATA).
"""
import json

import numpy as np
import torch
from matplotlib.colors import ListedColormap
from sklearn.model_selection import train_test_split

import mlp
from style import plt

torch.set_num_threads(1)
MEMBERS, SPLITS = 10, 5
BOX = (-12.0, 12.0, -10.0, 10.0)  # the demo's zoomed-out view
CELL = 0.2


def nearest(points, reference, skip_self=False):
    """Distance from each point to its nearest reference point."""
    out = []
    for chunk in np.array_split(points, max(1, len(points) // 2000)):
        d = np.sqrt(((chunk[:, None, :] - reference[None, :, :]) ** 2).sum(-1))
        if skip_self:
            d = np.sort(d, axis=1)[:, 1:]
        out.append(d.min(1))
    return np.concatenate(out)


def ensemble(x, y, points):
    """Class-1 votes of MEMBERS networks, each with its own split and starting weights."""
    votes = []
    for s in range(MEMBERS):
        xtr, xv, ytr, yv = train_test_split(x, y, test_size=0.2, random_state=s, stratify=y)
        mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
        torch.manual_seed(s)
        m = mlp.MLP()
        mlp.train(m, (xtr - mu) / sd, ytr, (xv - mu) / sd, yv)
        votes.append(mlp.proba(m, (points - mu) / sd) > 0.5)
    return np.array(votes)


def main():
    x, y, _ = mlp.load()
    gx, gy = np.meshgrid(np.arange(BOX[0] + CELL / 2, BOX[1], CELL), np.arange(BOX[2] + CELL / 2, BOX[3], CELL))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    rows = {k: [] for k in ["answer everything", "networks disagree", "far from data", "either"]}
    for split in range(SPLITS):
        xr, xt, yr, yt = train_test_split(x, y, test_size=0.2, random_state=100 + split, stratify=y)
        limit = float(np.quantile(nearest(xr, xr, skip_self=True), 0.99))
        points = np.vstack([xt, grid]) if split == 0 else xt
        votes = ensemble(xr, yr, points)
        share = votes.mean(0)
        pred = share[:len(xt)] > 0.5
        split_vote = (share > 0) & (share < 1)
        far = nearest(points, xr) > limit
        for name, flag in [("answer everything", np.zeros_like(far)), ("networks disagree", split_vote),
                           ("far from data", far), ("either", split_vote | far)]:
            ok, f = pred == yt, flag[:len(xt)]
            rows[name].append([1 - f.mean(), ok[~f].mean(), ok[f].mean() if f.any() else np.nan, f.sum()])
        if split == 0:
            g_split, g_far = split_vote[len(xt):], far[len(xt):]
            g_class = share[len(xt):] > 0.5
            first_limit = limit
    out = {"members": MEMBERS, "splits": SPLITS, "distance_limit_first_split": first_limit, "rules": {}}
    for name, v in rows.items():
        v = np.array(v, dtype=float)
        out["rules"][name] = {"coverage": float(v[:, 0].mean()), "accuracy_answered": float(v[:, 1].mean()),
                              "accuracy_abstained": None if np.isnan(v[:, 2]).all() else float(np.nansum(v[:, 2] * v[:, 3]) / v[:, 3].sum()),
                              "abstained_rows_total": int(v[:, 3].sum())}
    out["grid"] = {"far_share": float(g_far.mean()), "far_but_unanimous_share_of_far": float((~g_split[g_far]).mean())}
    (mlp.ROOT / "results/abstain.json").write_text(json.dumps(out, indent=2))

    # coarse near/far mask for the demo (distance to the nearest labelled point, no points stored)
    limit = float(np.quantile(nearest(x, x, skip_self=True), 0.99))
    near = (nearest(grid, x) <= limit).reshape(gx.shape)
    (mlp.ROOT / "results/near_mask.json").write_text(json.dumps(
        {"box": BOX, "cell": CELL, "rows": ["".join("1" if v else "0" for v in row) for row in near]}, separators=(",", ":")))

    answer = np.where(g_far | g_split, 2, g_class.astype(int)).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(7, 5.4))
    ax.imshow(answer, origin="lower", extent=BOX, cmap=ListedColormap(["#2f6db5", "#e8862a", "#d9d9d9"]), vmin=0, vmax=2)
    ax.set_title("Blue: class 0.  Orange: class 1.  Grey: don't know")
    fig.tight_layout()
    fig.savefig(mlp.ROOT / "figures/11_dont_know.png", dpi=160)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
