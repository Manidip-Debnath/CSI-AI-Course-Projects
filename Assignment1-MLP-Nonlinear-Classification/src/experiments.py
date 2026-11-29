"""Extension experiments. Writes results/results.json and results/*.csv|npz.

Needs train.csv and test.csv in data/ (or set A1_DATA).
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

import mlp

torch.set_num_threads(1)
RES = mlp.ROOT / "results"
SEEDS = range(20)


def split(x, y, seed):
    return train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)


def run(x, y, seed, hidden=(64, 64), activation=nn.ReLU, scale=True, transform=None):
    xtr, xva, ytr, yva = split(x, y, seed)
    if transform:
        xtr, xva = transform(xtr), transform(xva)
    if scale:
        xtr, xva = mlp.standardise(xtr, xtr, xva)
    torch.manual_seed(seed)
    model = mlp.MLP(hidden, activation, inputs=xtr.shape[1])
    h = mlp.train(model, xtr, ytr, xva, yva)
    first = next((i + 1 for i, a in enumerate(h["val_acc"]) if a >= 0.94), None)
    return {"best": h["best"], "final": h["final"], "first_epoch_94": first, "curve": h["val_acc"], "model": model}


def summary(runs):
    b, f = np.array([r["best"] for r in runs]), np.array([r["final"] for r in runs])
    e = [r["first_epoch_94"] for r in runs]
    reached = [v for v in e if v is not None]
    return {"best_mean": b.mean(), "best_sd": b.std(ddof=1), "final_mean": f.mean(), "final_sd": f.std(ddof=1),
            "reached_94": len(reached), "median_epoch_94": float(np.median(reached)) if reached else None, "n": len(runs)}


def quadratic(a):
    return np.c_[a, a ** 2, a[:, 0] * a[:, 1]].astype(np.float32)


def main():
    RES.mkdir(exist_ok=True)
    out = {}

    # 0. Reproduce the submission
    r = mlp.reproduce()
    x, y, xte, mu, sd = r["x"], r["y"], r["xte"], r["mu"], r["sd"]
    va, tr = r["val_idx"], r["train_idx"]
    z = (x - mu) / sd
    p = mlp.proba(r["model"], z[va])
    yp, yv = (p > 0.5).astype(int), y[va]
    sub = pd.read_csv(mlp.ROOT / "submission/assignment1_manidipdeb_predictions.csv")["predicted_label"].to_numpy()
    pte = mlp.proba(r["model"], (xte - mu) / sd)
    pos, neg = p[yv == 1], p[yv == 0]
    out["reproduction"] = {
        "val_accuracy": float((yp == yv).mean()),
        "confusion": [[int(((yv == a) & (yp == b)).sum()) for b in (0, 1)] for a in (0, 1)],
        "auc": float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()),
        "same_as_submitted": int(((pte > 0.5) == sub).sum()), "test_rows": len(sub),
        "brier": float(((p - yv) ** 2).mean())}
    torch.save({k: v for k, v in r["model"].state_dict().items()}, RES / "model.pt")
    np.savez(RES / "reproduced.npz", mu=mu, sd=sd, p_val=p, y_val=yv,
             **{k.replace(".", "_"): v.numpy() for k, v in r["model"].state_dict().items()})
    print("reproduction", out["reproduction"], flush=True)

    # 1. Linear baselines on the submission's split
    lr = LogisticRegression().fit(z[tr], y[tr])
    q = quadratic(x)
    qz = mlp.standardise(q[tr], q)[0]
    lrq = LogisticRegression(max_iter=5000).fit(qz[tr], y[tr])
    out["baselines"] = {"majority_class": float(max(yv.mean(), 1 - yv.mean())),
                        "logistic_x1_x2": float(lr.score(z[va], yv)),
                        "logistic_quadratic": float(lrq.score(qz[va], yv))}
    print("baselines", out["baselines"], flush=True)

    # 2. Standardisation on or off
    on = [run(x, y, s) for s in SEEDS]
    off = [run(x, y, s, scale=False) for s in SEEDS]
    big = [run(x, y, s, scale=False, transform=lambda a: a * 100) for s in SEEDS]
    out["standardisation"] = {"standardised": summary(on), "raw": summary(off), "raw_times_100": summary(big),
                              "paired_diff_mean": float(np.mean([a["best"] - b["best"] for a, b in zip(on, off)]))}
    np.savez(RES / "curves.npz", standardised=[a["curve"] for a in on], raw=[a["curve"] for a in off],
             raw_times_100=[a["curve"] for a in big])
    print("standardisation", out["standardisation"], flush=True)

    # 3. Network size and activation
    sizes = {"linear": (), "2": (2,), "4": (4,), "8": (8,), "16": (16,), "64": (64,), "32-32": (32, 32),
             "64-64": (64, 64), "128-64": (128, 64)}
    out["sizes"] = {}
    for name, h in sizes.items():
        runs = [run(x, y, s, hidden=h) for s in range(10)]
        out["sizes"][name] = summary(runs) | {"parameters": sum(v.numel() for v in runs[0]["model"].parameters())}
        print(name, out["sizes"][name]["best_mean"], flush=True)
    out["activations"] = {n: summary([run(x, y, s, activation=a) for s in range(10)])
                          for n, a in [("ReLU", nn.ReLU), ("Tanh", nn.Tanh), ("none", None)]}

    # 4. Choosing the epoch on the validation set: score the same model on data it did not choose on
    rows = []
    for s in SEEDS:
        xdev, xho, ydev, yho = split(x, y, 100 + s)
        xtr, xv, ytr, yv2 = split(xdev, ydev, s)
        a, b, c = mlp.standardise(xtr, xtr, xv, xho)
        torch.manual_seed(s)
        m = mlp.MLP()
        h = mlp.train(m, a, ytr, b, yv2)
        rows.append((h["best"], float(((mlp.proba(m, c) > 0.5) == yho).mean())))
    rows = np.array(rows)
    out["checkpoint_optimism"] = {"validation_mean": rows[:, 0].mean(), "holdout_mean": rows[:, 1].mean(),
                                  "holdout_sd": rows[:, 1].std(ddof=1), "n": len(rows)}

    # 5. Five-fold cross-validation
    folds = []
    for k, (i, j) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(x, y)):
        xtr, xv, ytr, yv2 = split(x[i], y[i], k)
        a, b, c = mlp.standardise(xtr, xtr, xv, x[j])
        torch.manual_seed(k)
        m = mlp.MLP()
        mlp.train(m, a, ytr, b, yv2)
        folds.append(float(((mlp.proba(m, c) > 0.5) == y[j]).mean()))
    out["cross_validation"] = {"folds": folds, "mean": float(np.mean(folds)), "sd": float(np.std(folds, ddof=1))}

    # 6. Twenty seeds: agreement on the test rows and behaviour on a wide grid
    gx, gy = np.meshgrid(np.linspace(-10, 10, 201), np.linspace(-8, 8, 161))
    grid = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)
    votes_grid, votes_test, left = [], [], []
    for s in SEEDS:
        xtr, xv, ytr, yv2 = split(x, y, s)
        m_, s_ = xtr.mean(0), xtr.std(0) + 1e-8
        torch.manual_seed(s)
        m = mlp.MLP()
        mlp.train(m, (xtr - m_) / s_, ytr, (xv - m_) / s_, yv2)
        votes_grid.append(mlp.proba(m, (grid - m_) / s_) > 0.5)
        votes_test.append(mlp.proba(m, (xte - m_) / s_) > 0.5)
        left.append(float(mlp.proba(m, (np.array([[-8.0, 0.5]], np.float32) - m_) / s_)[0]))
    vg, vt = np.mean(votes_grid, 0), np.mean(votes_test, 0)
    out["seeds"] = {"test_rows_all_agree": int(((vt == 0) | (vt == 1)).sum()),
                    "majority_vs_submitted": int(((vt > 0.5) == sub).sum()),
                    "class0_at_minus8": int(sum(v < 0.5 for v in left))}
    np.savez_compressed(RES / "grid.npz", share_class1=vg.reshape(gx.shape), submitted=(
        mlp.proba(r["model"], (grid - mu) / sd).reshape(gx.shape)))
    gz = mlp.proba(r["model"], (grid - mu) / sd).reshape(gx.shape)
    out["boundary"] = {"submitted_class0_touches_grid_edge": bool(
        (np.r_[gz[0], gz[-1], gz[:, 0], gz[:, -1]] < 0.5).any()),
        "training_range": [x.min(0).tolist(), x.max(0).tolist()],
        "p_at_minus8": float(mlp.proba(r["model"], (np.array([[-8.0, 0.5]], np.float32) - mu) / sd)[0])}

    (RES / "results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
