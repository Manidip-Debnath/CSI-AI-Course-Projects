"""Banner, glance card, looping GIFs and PNG charts, from the submitted code and results/."""
import heapq
import json
import math
import warnings

import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

import followups
import submitted
import style
from style import plt

ROOT = submitted.ROOT
FIG, ANIM, ASSETS = ROOT / "figures", ROOT / "figures/anim", ROOT / "assets"
S = followups.S
R = json.loads((ROOT / "results/followups.json").read_text())
INK, GOLD, GREY, BLUE, RED, GREEN = "#111111", "#a8894e", "#b9b9b9", "#2f6db5", "#b8452f", "#3d8a5f"
RC = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 10,
      "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def gif(frames, path, step=110, hold=2200):
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=[step] * (len(pal) - 1) + [hold], loop=0,
                optimize=True)


def frames_of(n, draw, name, png, size=(8, 3.8), cols=1, step=110, keep=None):
    """keep: which frame (1-based) to save as the still PNG; the last one by default."""
    out = []
    with plt.rc_context(RC):
        for k in range(1, n + 1):
            fig, ax = plt.subplots(1, cols, figsize=size, dpi=110)
            draw(ax, k)
            fig.tight_layout()
            out.append(grab(fig))
            if k == (keep or n):
                fig.savefig(FIG / png, dpi=180)
            plt.close(fig)
    gif(out, ANIM / f"{name}.gif", step)


def floor_image(ax, expanded, route, title):
    img = np.ones((6, 10, 3))
    for r, row in enumerate(S.FLOOR):
        for c, ch in enumerate(row):
            if ch == "#":
                img[r, c] = (.07, .07, .07)
    for cell in expanded:
        img[cell] = (.88, .80, .60)
    for cell in route or []:
        img[cell] = (.18, .43, .71)
    ax.imshow(img)
    for mark, cell in (("S", S.FLOOR_START), ("G", S.FLOOR_GOAL)):
        ax.text(cell[1], cell[0], mark, ha="center", va="center", fontweight="bold", fontsize=13,
                color="white" if route else INK)
    ax.set_xticks(np.arange(-.5, 10), minor=True)
    ax.set_yticks(np.arange(-.5, 6), minor=True)
    ax.grid(which="minor", color="#ddd")
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_title(title)


def search():
    runs = [("Manhattan distance", S.route_m, S.expanded_m), ("h = 0", S.route_u, S.expanded_u)]
    steps = list(range(1, 54, 2)) + [53]

    def draw(axes, k):
        n = steps[k - 1]
        for ax, (name, route, expanded) in zip(axes, runs):
            done = n >= len(expanded)
            floor_image(ax, expanded[:n], route if done else None, f"{name}: {min(n, len(expanded))} cells expanded")

    frames_of(len(steps), draw, "astar_floor", "01_astar.png", (10, 3.3), 2, 120)


def mcts_sizes():
    sizes = [(7, 300), (10, 300), (13, 300), (16, 300), (13, 1000), (16, 3000)]
    rows = {(r["n"], r["iterations"]): r["correct"] for r in R["mcts"]["larger_budget"] + R["mcts"]["budget"] + R["mcts"]["sizes"]}
    labels = [f"{n} matches\n{it} iterations" for n, it in sizes]

    def draw(ax, k):
        share = k / 18
        ax.bar(labels, [100 * rows[s] * share for s in sizes], color=[GOLD] * 4 + [BLUE] * 2)
        ax.axhline(50, color=RED, ls="--", lw=1.5, label="coin flip between the two moves")
        ax.set_ylim(0, 118)
        ax.set_ylabel("seeds choosing the winning move, %")
        ax.legend(loc="upper right")

    frames_of(18, draw, "mcts_sizes", "02_mcts.png", step=80)


def overfitting():
    rng = np.random.default_rng(0)
    sets = [(S.x_train, S.y_train)] + [followups.delivery_data(rng)[:2] for _ in range(15)]

    def draw(axes, k):
        x, y = sets[k - 1]
        grid = np.linspace(x.min(), x.max(), 300)
        for ax, degree in zip(axes, (1, 3, 9)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                coef = np.polyfit(x, y, degree)
            ax.plot(grid, 4 * grid + 6, color=GREY, ls="--", label="rule behind the data")
            ax.plot(grid, np.polyval(coef, grid), color=GOLD, lw=2.2, label="fit")
            ax.scatter(x, y, color=INK, s=18, zorder=3)
            ax.set_xlim(.4, 5.1)
            ax.set_ylim(0, 35)
            ax.set_title(f"degree {degree}")
        axes[0].legend(loc="upper left")
        axes[1].set_xlabel("notebook's 10 deliveries" if k == 1 else f"another draw of 10 deliveries ({k - 1})")

    frames_of(len(sets), draw, "overfitting", "03_polynomials.png", (10, 3.2), 3, 700, keep=1)


def knn():
    ks = [1, 3, 5, 9, 15, 21, 31, 39, 40]
    xs, ys = np.linspace(0, 7, 150), np.linspace(0, 8, 160)
    grid = np.array([[x, y] for y in ys for x in xs])
    pred = followups.knn_all(S.X_train_c, S.y_train_c, grid, ks)
    test = followups.knn_all(S.X_train_c, S.y_train_c, S.X_test_c, ks)

    def draw(ax, i):
        k = ks[i - 1]
        ax.imshow(pred[k].reshape(len(ys), len(xs)), origin="lower", extent=(0, 7, 0, 8), aspect="auto",
                  cmap=plt.matplotlib.colors.ListedColormap(["#d6e4f5", "#f3ddc9"]), vmin=0, vmax=1)
        for label, colour, name in ((0, BLUE, "on time"), (1, "#d9822b", "late")):
            ax.scatter(*S.X_test_c[S.y_test_c == label].T, color=colour, s=20, label=f"{name} (test)")
        ax.set_title(f"k = {k}: test accuracy {np.mean(test[k] == S.y_test_c):.3f}")
        ax.set_xlabel("distance (km)")
        ax.set_ylabel("traffic level")
        ax.legend(loc="upper left")

    frames_of(len(ks), draw, "knn", "04_knn.png", (6.5, 4.2), step=800, keep=5)


def voi():
    p = np.linspace(.005, .995, 300)
    v = [S.value_of_information(x, S.SENSOR, S.UTILITY) for x in p]
    marks = [.01, .03, .05, .08, .1, .12, .15, .2, .25, .3, .34, .45]

    def draw(ax, k):
        q = marks[k - 1]
        now = S.value_of_information(q, S.SENSOR, S.UTILITY)
        ax.plot(p, v, color=INK, lw=2)
        ax.axvspan(R["sensor"]["useful_from"], R["sensor"]["useful_to"], color=GOLD, alpha=.15)
        ax.scatter([q], [now], color=RED, s=70, zorder=3)
        ax.set_xlim(0, .6)
        ax.set_ylim(0, .72)
        ax.set_xlabel("P(rain) before the reading")
        ax.set_ylabel("value of the sensor")
        ax.set_title(f"P(rain) = {q:.2f}: value {now:.3f}  (shaded: the only range where it is worth anything)")

    frames_of(len(marks), draw, "voi", "05_voi.png", step=500, keep=5)


def qlearning():
    curves = R["q_curves"]
    episodes = np.arange(10, 501, 10)
    colours = {"0.1": GREY, "0.2": BLUE, "0.3": GOLD, "0.5": GREEN}

    def draw(ax, k):
        n = math.ceil(50 * k / 25)
        for e, y in curves.items():
            ax.plot(episodes[:n], 100 * np.array(y[:n]), color=colours[e], lw=2.4, label=f"epsilon = {e}")
        ax.set_xlim(0, 500)
        ax.set_ylim(0, 105)
        ax.set_xlabel("episodes")
        ax.set_ylabel("seeds with optimal greedy actions, %")
        ax.set_title("1,000 seeds for each epsilon")
        ax.legend(loc="center right")

    frames_of(25, draw, "q_learning", "06_q.png", step=90)


def policy():
    ups = tuple(range(1, 101))
    _, _, snap = followups.policy_runs(5000, 100, record=ups)
    data = np.array([np.full(5000, .5)] + [snap[u] for u in ups])
    lo, mid, hi = np.percentile(data, [5, 50, 95], axis=1)

    def draw(ax, k):
        n = math.ceil(101 * k / 25)
        ax.fill_between(range(n), lo[:n], hi[:n], color=GOLD, alpha=.25, lw=0, label="5th to 95th percentile, 5,000 seeds")
        ax.plot(mid[:n], color=GOLD, lw=2.4, label="median")
        ax.plot(S.pi_B[:n], color=INK, lw=1.5, label="the notebook's run (seed 0)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("update (8 trips each)")
        ax.set_ylabel("P(route B)")
        ax.legend(loc="lower right")

    frames_of(25, draw, "policy", "07_policy.png", step=90)


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def banner():
    """OU logos stay still; under the title a robot drives the A* route across the depot floor."""
    top = Image.open(ASSETS / "ou_logos.png").convert("RGB")
    lines = [("Four Core Skills of AI", font(30, True), (255, 255, 255), 308),
             ("search  |  learning  |  uncertainty  |  reward", font(18, True), (201, 169, 106), 340),
             ("Oakland University student course project  -  AI course, Assignment 7  -  Manidip Debnath", font(14, True),
              (200, 200, 200), 466)]
    cell, left, up = 15, 525, 362
    order = S.expanded_m
    states = [(order[:i], []) for i in range(1, len(order) + 1, 2)] + [(order, S.route_m[:i]) for i in range(1, len(S.route_m) + 1)]
    states += [states[-1]] * 6
    frames = []
    for expanded, route in states:
        img = Image.new("RGB", (1200, 480), (11, 11, 11))
        img.paste(top, (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 282, 1200, 285], fill=(136, 113, 73))
        for text, f, colour, ly in lines:
            d.text((600, ly), text, font=f, fill=colour, anchor="mm")
        for r, row in enumerate(S.FLOOR):
            for c, ch in enumerate(row):
                fill = (235, 235, 235) if ch == "#" else (90, 76, 45) if (r, c) in expanded else (38, 38, 38)
                if (r, c) in route:
                    fill = (201, 169, 106)
                d.rectangle([left + c * cell, up + r * cell, left + c * cell + cell - 2, up + r * cell + cell - 2], fill=fill)
        if route:
            r, c = route[-1]
            d.ellipse([left + c * cell + 2, up + r * cell + 2, left + c * cell + 11, up + r * cell + 11], fill=(255, 255, 255))
        frames.append(img)
    gif(frames, ASSETS / "banner.gif", 110, 900)
    frames[-1].save(ASSETS / "banner.png")


def glance():
    q = {r["epsilon"]: r for r in R["q"]["500"]}
    cards = [(f"{R['ties']['Manhattan']['min']} to {R['ties']['Manhattan']['max']}", "cells A* expands, by tie order"),
             (f"{100 * R['polynomials']['line_best']:.0f}%", "draws where the line beats degree 3 and 9"),
             (f"{100 * q[0.3]['optimal']:.0f}%", "Q-learning seeds optimal, epsilon 0.3"),
             ("13 / 13", "submitted tests pass on rerun")]
    steps = ["search", "learn", "believe", "decide", "plan", "try", "improve"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" '
           'aria-label="Assignment 7 at a glance: ' + ", ".join(f"{label} {v}" for v, label in cards) + '">',
           "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#fff}.g{fill:#c9a96a}"
           ".card{animation:up .8s ease-out both}.flow{stroke:#c9a96a;stroke-width:2;stroke-dasharray:6 8;fill:none;"
           "animation:run 1s linear infinite}.box{fill:#1d1d1d;stroke:#887149}.glow{animation:pulse 2.4s ease-in-out infinite}"
           "@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}"
           "@keyframes run{to{stroke-dashoffset:-28}}@keyframes pulse{0%,100%{opacity:.45}50%{opacity:1}}"
           "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>",
           '<rect width="1000" height="300" rx="16" fill="#111"/>',
           '<text x="40" y="44" font-size="24" font-weight="bold">Assignment 7 at a glance</text>',
           '<path class="flow" d="M60 115H940"/>']
    for i, name in enumerate(steps):
        x = 40 + i * 134
        out.append(f'<rect class="box glow" style="animation-delay:{i * .3:.1f}s" x="{x}" y="90" width="116" height="50" rx="9"/>'
                   f'<text x="{x + 58}" y="120" font-size="14" text-anchor="middle">{name}</text>')
    for i, (v, label) in enumerate(cards):
        x = 40 + i * 233
        out.append(f'<g class="card" style="animation-delay:{.2 + i * .25:.2f}s"><rect class="box" x="{x}" y="190" width="218" '
                   f'height="82" rx="10"/><text x="{x + 109}" y="230" font-size="28" font-weight="bold" '
                   f'text-anchor="middle" class="g">{v}</text><text x="{x + 109}" y="256" font-size="12" '
                   f'text-anchor="middle">{label}</text></g>')
    out.append("</svg>")
    (ASSETS / "glance.svg").write_text("\n".join(out))


if __name__ == "__main__":
    for step in (search, mcts_sizes, overfitting, knn, voi, qlearning, policy, banner, glance):
        step()
        print(step.__name__, flush=True)
