"""Follow-up experiments: disagreement, calibration, other models, label noise, small networks, training GIF.

Needs train.csv and test.csv in data/ (or set A1_DATA).
"""
import json

import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import mlp
import style
from style import plt

torch.set_num_threads(1)
FIG, RES = mlp.ROOT / "figures", mlp.ROOT / "results"
SEEDS = range(10)


def split(x, y, seed):
    xtr, xva, ytr, yva = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    a, b = mlp.standardise(xtr, xtr, xva)
    return xtr, a, b, ytr, yva


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def stats(v):
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}


def boundary(ax, p, x, y, xs, ys):
    ax.contourf(xs, ys, p, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=.7)
    ax.scatter(x[:, 0], x[:, 1], c=y, s=3, cmap="RdBu_r", edgecolors="none")


def disagreement(x):
    share = np.load(RES / "grid.npz")["share_class1"]           # 20 networks, from experiments.py
    split_share = np.minimum(share, 1 - share)                  # 0 = unanimous, 0.5 = evenly split
    fig, ax = plt.subplots(figsize=(7, 4.6))
    im = ax.imshow(split_share, origin="lower", extent=(-10, 10, -8, 8), cmap="magma_r", vmin=0, vmax=.5, aspect="auto")
    lo, hi = x.min(0), x.max(0)
    ax.add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, ls="--"))
    ax.set_title("Where 20 networks disagree (dashed box: training range)")
    fig.colorbar(im, ax=ax, label="share of networks in the minority")
    save(fig, "06_disagreement.png")
    gx, gy = np.meshgrid(np.linspace(-10, 10, share.shape[1]), np.linspace(-8, 8, share.shape[0]))
    inside = (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
    split = (share > 0) & (share < 1)
    return {"any_disagreement_inside_box": float(split[inside].mean()),
            "any_disagreement_outside_box": float(split[~inside].mean())}


def calibration():
    z = np.load(RES / "reproduced.npz")                         # submitted model on its validation rows
    p, y = np.clip(z["p_val"].astype(float), 1e-7, 1 - 1e-7), z["y_val"].astype(float)
    logit = np.log(p / (1 - p))
    order = np.random.default_rng(0).permutation(len(y))
    fit, test = order[:len(y) // 2], order[len(y) // 2:]
    temps = np.linspace(.25, 5, 476)

    def nll(t, i):
        q = np.clip(1 / (1 + np.exp(-logit[i] / t)), 1e-7, 1 - 1e-7)
        return -np.mean(y[i] * np.log(q) + (1 - y[i]) * np.log(1 - q))

    t = float(min(temps, key=lambda v: nll(v, fit)))
    out = {"temperature": t}
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    for name, temp in [("before", 1.0), ("after", t)]:
        q = 1 / (1 + np.exp(-logit[test] / temp))
        bins = np.minimum((q * 10).astype(int), 9)
        used = [b for b in range(10) if (bins == b).any()]
        mean_p = [q[bins == b].mean() for b in used]
        rate = [y[test][bins == b].mean() for b in used]
        ece = sum((bins == b).mean() * abs(q[bins == b].mean() - y[test][bins == b].mean()) for b in used)
        out[name] = {"nll": float(nll(temp, test)), "ece": float(ece)}
        ax.plot(mean_p, rate, "o-", label=f"{name} (ECE {ece:.3f})")
    ax.set_xlabel("predicted probability of class 1")
    ax.set_ylabel("observed share of class 1")
    ax.set_title("Calibration on 300 held-back rows")
    ax.legend()
    save(fig, "07_calibration.png")
    return out


def models(x, y):
    makers = {"MLP 64-64": None, "RBF SVM": lambda s: SVC(), "15 nearest neighbours": lambda s: KNeighborsClassifier(15),
              "Random forest": lambda s: RandomForestClassifier(200, random_state=s)}
    acc = {k: [] for k in makers}
    for s in SEEDS:
        _, a, b, ytr, yva = split(x, y, s)
        for name, make in makers.items():
            if make is None:
                torch.manual_seed(s)
                acc[name].append(mlp.train(mlp.MLP(), a, ytr, b, yva)["final"])
            else:
                acc[name].append(float(make(s).fit(a, ytr).score(b, yva)))
    out = {k: stats(v) for k, v in acc.items()}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(list(out), [v["mean"] * 100 for v in out.values()], xerr=[v["sd"] * 100 for v in out.values()], color=style.GOLD)
    ax.set_xlim(85, 100)
    ax.set_xlabel("validation accuracy, % (10 splits, bars start at 85)")
    save(fig, "08_models.png")
    return out


def noise(x, y):
    out = {}
    for rate in [0, .05, .1, .2, .3]:
        acc = []
        for s in SEEDS:
            _, a, b, ytr, yva = split(x, y, s)
            flip = np.random.default_rng(s).random(len(ytr)) < rate
            torch.manual_seed(s)
            acc.append(mlp.train(mlp.MLP(), a, np.where(flip, 1 - ytr, ytr), b, yva)["final"])
        out[f"{rate:.2f}"] = stats(acc)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.errorbar([float(k) * 100 for k in out], [v["mean"] * 100 for v in out.values()],
                yerr=[v["sd"] * 100 for v in out.values()], fmt="o-", color=style.GOLD)
    ax.set_xlabel("training labels flipped, %")
    ax.set_ylabel("last-epoch accuracy on clean rows, %")
    save(fig, "09_label_noise.png")
    return out


def grid_for(x):
    xs = np.linspace(x[:, 0].min() - .5, x[:, 0].max() + .5, 160)
    ys = np.linspace(x[:, 1].min() - .5, x[:, 1].max() + .5, 160)
    gx, gy = np.meshgrid(xs, ys)
    return xs, ys, np.c_[gx.ravel(), gy.ravel()].astype(np.float32)


def small_networks(x, y):
    xtr, a, b, ytr, yva = split(x, y, 0)
    xs, ys, g = grid_for(x)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    out = {}
    for ax, units in zip(axes, [2, 4, 8]):
        torch.manual_seed(0)
        m = mlp.MLP((units,))
        h = mlp.train(m, a, ytr, b, yva)
        out[str(units)] = h["best"]
        boundary(ax, mlp.proba(m, (g - mu) / sd).reshape(160, 160), x[::3], y[::3], xs, ys)
        ax.set_title(f"{units} units: {h['best']:.1%}")
    fig.suptitle("One run each (same seed); averages over 10 seeds differ")
    save(fig, "10_small_networks.png")
    return out


def training_gif(x, y):
    xtr, a, _, ytr, _ = split(x, y, 0)
    xs, ys, g = grid_for(x)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
    torch.manual_seed(0)
    m = mlp.MLP((8, 8))
    opt, loss = torch.optim.Adam(m.parameters(), lr=1e-2), torch.nn.BCEWithLogitsLoss()
    at, yt = torch.as_tensor(a), torch.as_tensor(ytr.astype(np.float32))
    frames, step = [], 0
    marks = [0, 2, 4, 6, 9, 12, 16, 20, 25, 30, 38, 46, 56, 70, 90, 120, 160, 220, 300]
    while step <= marks[-1]:
        if step in marks:
            fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=100)
            boundary(ax, mlp.proba(m, (g - mu) / sd).reshape(160, 160), x[::3], y[::3], xs, ys)
            ax.set_title(f"Training step {step}")
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("P", palette=Image.ADAPTIVE))
            plt.close(fig)
        i = torch.randperm(len(at))[:64]
        opt.zero_grad()
        loss(m(at[i]), yt[i]).backward()
        opt.step()
        step += 1
    frames[0].save(FIG / "training.gif", save_all=True, append_images=frames[1:], duration=[350] * (len(frames) - 1) + [2500], loop=0)


def main():
    x, y, _ = mlp.load()
    out = {"disagreement": disagreement(x), "calibration": calibration(), "models": models(x, y),
           "label_noise": noise(x, y), "small_networks": small_networks(x, y)}
    training_gif(x, y)
    (RES / "more_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
