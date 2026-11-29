"""Charts from results/ (and the data, for the scatter points)."""
import json

import numpy as np

import mlp
import style

R = json.loads((mlp.ROOT / "results/results.json").read_text())
RES = mlp.ROOT / "results"
BLUE, ORANGE = "#2f6db5", "#e8862a"


def bars(ax, names, values, errs, base, ylabel, low=0.45):
    ax.bar(range(len(names)), values, yerr=errs, color=style.GOLD, capsize=3)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(low, 1.02)
    ax.set_ylabel(ylabel)
    for i, v in enumerate(values):
        ax.text(i, low + .02, f"{v:.3f}", ha="center", color="white", fontsize=base - 2, fontweight="bold")


def baselines(ax, base):
    b = R["baselines"]
    bars(ax, ["majority\nclass", "logistic\n(x1, x2)", "logistic\n+ squares", "MLP\n64-64"],
         [b["majority_class"], b["logistic_x1_x2"], b["logistic_quadratic"], R["reproduction"]["val_accuracy"]],
         None, base, "validation accuracy")


def sizes(ax, base):
    s = R["sizes"]
    bars(ax, list(s), [v["best_mean"] for v in s.values()], [v["best_sd"] for v in s.values()], base - 1,
         "validation accuracy")
    ax.set_xlabel("hidden units (10 seeds each)")


def scaling(ax, base):
    c = np.load(RES / "curves.npz")
    for key, label, color, ls in [("standardised", "standardised", style.BLACK, "-"), ("raw", "raw inputs", style.GOLD, "--"),
                                  ("raw_times_100", "raw inputs x 100", style.GREY, "-")]:
        ax.plot(range(1, 101), c[key].mean(0), label=label, color=color, ls=ls)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean validation accuracy (20 seeds)")
    ax.set_ylim(0.7, 0.975)
    ax.legend(loc="lower right")


def outside(axes, base):
    g = np.load(RES / "grid.npz")
    x, y, _ = mlp.load()
    ext = [-10, 10, -8, 8]
    for ax, key, title in [(axes[0], "submitted", "Reproduced model: P(class 1)"),
                           (axes[1], "share_class1", "20 seeds: share voting class 1")]:
        im = ax.imshow(g[key], origin="lower", extent=ext, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto")
        ax.scatter(x[:, 0], x[:, 1], s=1, c=np.where(y == 1, ORANGE, BLUE))
        ax.add_patch(__import__("matplotlib").patches.Rectangle(
            x.min(0), *(x.max(0) - x.min(0)), fill=False, ls="--", lw=1))
        ax.set_title(title)
        ax.set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].figure.colorbar(im, ax=axes, fraction=.025)


def reliability(ax, base):
    z = np.load(RES / "reproduced.npz")
    p, y = z["p_val"], z["y_val"]
    bins = np.minimum((p * 5).astype(int), 4)
    xs = [p[bins == k].mean() for k in range(5) if (bins == k).any()]
    ys = [y[bins == k].mean() for k in range(5) if (bins == k).any()]
    ax.plot([0, 1], [0, 1], ls=":", color=style.GREY)
    ax.plot(xs, ys, "o-", color=style.GOLD)
    for k, xv, yv in zip([k for k in range(5) if (bins == k).any()], xs, ys):
        ax.annotate(f"n={int((bins == k).sum())}", (xv, yv), textcoords="offset points", xytext=(5, -10), fontsize=base - 2)
    ax.set_xlabel("predicted probability of class 1")
    ax.set_ylabel("observed share of class 1")


style.both_sizes("01_baselines.png", baselines)
style.both_sizes("02_scaling.png", scaling)
style.both_sizes("03_sizes.png", sizes)
# the boundary figure has its own layout (shared colour bar)
for folder, size, base in [(style.ROOT / "figures", (9.0, 3.6), 9), (style.ROOT / "figures/slides", (12.5, 5.0), 14)]:
    with style.plt.rc_context({"font.size": base, "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans"]}):
        fig, axes = style.plt.subplots(1, 2, figsize=size, sharey=True, layout="constrained")
        outside(axes, base)
        fig.savefig(folder / "04_outside_data.png", dpi=200)
        style.plt.close(fig)
style.both_sizes("05_reliability.png", reliability)
