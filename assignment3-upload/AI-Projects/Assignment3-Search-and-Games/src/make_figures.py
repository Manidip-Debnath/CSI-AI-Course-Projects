"""Banner, glance card, looping GIFs and PNG charts, from the submitted code and results/."""
import json
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from matplotlib.patches import Rectangle

import submitted
import style
from style import plt

ROOT = submitted.ROOT
FIG, ANIM, ASSETS = ROOT / "figures", ROOT / "figures/anim", ROOT / "assets"
S, G = submitted.search(), submitted.games()
R = json.loads((ROOT / "results/followups.json").read_text())
INK, GOLD, GREY, BLUE, RED, GREEN = "#111111", "#a8894e", "#b9b9b9", "#2f6db5", "#b8452f", "#3d8a5f"
ROADS = sorted({tuple(sorted(k)) for k in S.edges})
RC = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 10,
      "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def gif(frames, path, step=110, hold=2200):
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128, dither=Image.Dither.NONE) for f in frames]
    durations = [step] * (len(pal) - 1) + [hold]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)


def frames_of(n, draw, size=(8, 4.2), cols=1, name=None, png=None, step=110):
    out = []
    with plt.rc_context(RC):
        for k in range(1, n + 1):
            fig, ax = plt.subplots(1, cols, figsize=size, dpi=110)
            draw(ax, k)
            fig.tight_layout(rect=(0, .08, 1, 1) if name == "mcts_variants" else (0, 0, 1, 1))
            out.append(grab(fig))
            if k == n and png:
                fig.savefig(FIG / png, dpi=180)
            plt.close(fig)
    gif(out, ANIM / f"{name}.gif", step)


def expansion(problem, f):
    """Cities in the order the submitted best-first search expands them, and the final path."""
    order, original = [], problem.actions

    def spy(state):
        order.append(state)
        return original(state)

    problem.actions = spy
    node = S.best_first_search(problem, f)
    problem.actions = original
    return order, S.path_states(node), node.path_cost


def draw_map(ax, seen, path, start, goal, title):
    for a, b in ROADS:
        (x1, y1), (x2, y2) = S.vertices[a], S.vertices[b]
        ax.plot([x1, x2], [y1, y2], color="#d6d6d6", lw=1.4, zorder=1)
    if path:
        ax.plot([S.vertices[v][0] for v in path], [S.vertices[v][1] for v in path], color=RED, lw=3.5, zorder=2)
    for v, (x, y) in S.vertices.items():
        colour = GREEN if v == start else INK if v == goal else GOLD if v in seen else GREY
        ax.scatter([x], [y], s=210, color=colour, edgecolor="white", zorder=3)
        ax.text(x, y, v, color="white", ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


def race():
    p = S.RouteProblem("E", "T", map=S.romania)
    runs = [("Uniform-cost: g", expansion(p, S.g)), ("A*: g + h", expansion(p, lambda n: S.g(n) + p.h(n)))]
    longest = max(len(r[1][0]) for r in runs)

    def draw(axes, k):
        for ax, (name, (order, path, cost)) in zip(axes, runs):
            done = k > len(order)
            draw_map(ax, set(order[:k]), path if done else [], "E", "T",
                     f"{name}   expanded {min(k, len(order))}" + (f"   cost {cost}" if done else ""))

    frames_of(longest + 1, draw, (10, 4.4), 2, "astar_race", "01_astar_race.png", 260)


def weights():
    p = S.RouteProblem("O", "M", map=S.romania)
    ws = [0, 0.5, 1, 1.4, 2, 3, 4, 5]
    runs = [expansion(p, lambda n, w=w: S.g(n) + w * p.h(n)) for w in ws]

    def draw(ax, k):
        order, path, cost = runs[k - 1]
        draw_map(ax, set(order), path, "O", "M", f"weight {ws[k - 1]}: cost {cost}, expanded {len(order)}")

    frames_of(len(ws), draw, (6, 4.8), 1, "weight_sweep", step=800)


def allpairs():
    rows = R["routes_all_pairs"]
    names = [r["algorithm"] for r in rows]

    def draw(axes, k):
        share = k / 20
        for ax, key, title, scale in [(axes[0], "optimal", "optimal routes, % of 380 pairs", 100 / 380),
                                      (axes[1], "mean_expanded", "cities expanded, mean", 1)]:
            vals = [r[key] * scale for r in rows]
            bars = ax.barh(names, [v * share for v in vals], color=[INK, GOLD, GREY, GREY, GREY, RED])
            ax.set_xlim(0, max(vals) * 1.18)
            ax.set_title(title)
            ax.invert_yaxis()
            if k == 20:
                ax.bar_label(bars, labels=[f"{v:.0f}" if scale != 1 else f"{v:.1f}" for v in vals], padding=3)

    frames_of(20, draw, (9, 3.6), 2, "all_pairs", "02_all_pairs.png", 70)


def board(ax, state, numbers, title, cmax=None):
    ax.set_xlim(0, 3)
    ax.set_ylim(3, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for x in range(3):
        for y in range(3):
            mark = state[x, y]
            face = "white"
            if mark == "." and (x, y) in numbers and cmax:
                face = plt.cm.YlOrBr(0.05 + 0.6 * numbers[x, y] / cmax)
            ax.add_patch(Rectangle((x, y), 1, 1, fc=face, ec=INK, lw=1.4))
            if mark != ".":
                ax.text(x + .5, y + .5, mark, ha="center", va="center", fontsize=30, fontweight="bold",
                        color=BLUE if mark == "X" else RED)
            elif (x, y) in numbers:
                ax.text(x + .5, y + .5, str(numbers[x, y]), ha="center", va="center", fontsize=13)
    ax.set_title(title, fontsize=11)


def visits():
    game = G.TicTacToe()
    state = game.initial
    for move in [(0, 0), (1, 1), (0, 1), (2, 2)]:
        state = game.result(state, move)
    budgets = [9, 20, 40, 70, 110, 160, 230, 320, 430, 560, 720, 1000]

    def draw(ax, k):
        random.seed(3)
        n = budgets[k - 1]
        root = G.mcts_tree(state, game, N=n)
        counts = {a: child.N for child, a in root.children.items()}
        board(ax, state, counts, f"X to move: where {n} simulations go", max(counts.values()))

    frames_of(len(budgets), draw, (4.2, 4.4), 1, "mcts_visits", "03_mcts_visits.png", 350)


def variant_rows(opponent, n=1000):
    return {r["variant"]: r for r in R["mcts"] if r["opponent"] == opponent and r["simulations"] == n}


def tournaments():
    kinds = [("perfect, random among best", "against a perfect player"), ("random", "against a random player")]
    order = ["provided", "most visited", "draw credit", "both changes"]

    def draw(axes, k):
        share = k / 20
        for ax, (kind, title) in zip(axes, kinds):
            rows = variant_rows(kind)
            left = np.zeros(4)
            for key, colour in [("wins", INK), ("draws", GOLD), ("losses", RED)]:
                vals = np.array([100 * rows[v][key] / rows[v]["games"] for v in order])
                ax.barh(order, vals * share, left=left * share, color=colour, label=key)
                left += vals
            ax.set_xlim(0, 100)
            ax.set_title(f"{title}, % of {rows['provided']['games']} games")
            ax.invert_yaxis()
        handles, labels = axes[1].get_legend_handles_labels()
        axes[0].figure.legend(handles, labels, loc="lower center", ncol=3)

    frames_of(20, draw, (9.5, 3.4), 2, "mcts_variants", "04_mcts_variants.png", 70)


def budget():
    ns = [10, 30, 100, 300, 1000, 3000]

    def draw(ax, k):
        for variant, colour in [("provided", INK), ("both changes", GOLD)]:
            rows = [variant_rows("random", n)[variant] for n in ns]
            ys = [100 * (r["losses"]) / r["games"] for r in rows]
            ax.plot(ns[:k], ys[:k], "o-", color=colour, lw=2, label=variant)
        ax.set_xscale("log")
        ax.set_xlim(8, 4000)
        ax.set_ylim(0, max(100 * variant_rows("random", n)[v]["losses"] / variant_rows("random", n)[v]["games"]
                           for n in ns for v in ("provided", "both changes")) * 1.15)
        ax.set_xlabel("simulations per move")
        ax.set_ylabel("games lost to a random player, %")
        ax.legend()

    frames_of(len(ns), draw, (8, 3.8), 1, "mcts_budget", "05_mcts_budget.png", 450)


def depth():
    rows = R["depth_exhaustive"]

    def draw(ax, k):
        for r in rows[:k]:
            safe = r["X"]["worst"] >= 0 and r["O"]["worst"] >= 0
            ax.bar(r["depth"], 1, color=GOLD if safe else RED, width=.85)
            ax.text(r["depth"], .5, "never\nloses" if safe else "can\nlose", ha="center", va="center", color="white",
                    fontweight="bold")
        ax.set_xlim(-.6, 8.6)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xticks(range(9))
        ax.set_xlabel("depth cut-off d, checked against every opponent reply")

    frames_of(9, draw, (8, 2.4), 1, "depth", "06_depth.png", 350)


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def banner():
    """OU logos stay still; A* explores the assignment's road map behind the title."""
    top = Image.open(ASSETS / "ou_logos.png").convert("RGB")
    p = S.RouteProblem("N", "L", map=S.romania)
    order, path, cost = expansion(p, lambda n: S.g(n) + p.h(n))
    xs, ys = zip(*S.vertices.values())
    at = {v: (30 + (x - min(xs)) / (max(xs) - min(xs)) * 1140, 295 + (y - min(ys)) / (max(ys) - min(ys)) * 145)
          for v, (x, y) in S.vertices.items()}
    lines = [("Heuristic Search and Game-Tree Search", font(34, True), (255, 255, 255), 332),
             ("A*  |  minimax  |  alpha-beta  |  Monte Carlo tree search", font(18, True), (201, 169, 106), 372),
             ("Oakland University student course project  -  AI course, Assignment 3  -  Manidip Debnath", font(14, True),
              (200, 200, 200), 406)]
    frames = []
    for k in range(1, len(order) + len(path) + 1):
        img = Image.new("RGB", (1200, 450), (11, 11, 11))
        img.paste(top, (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 282, 1200, 285], fill=(136, 113, 73))
        for a, b in ROADS:
            d.line([at[a], at[b]], fill=(45, 45, 45), width=2)
        for v in order[:k]:
            x, y = at[v]
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(120, 100, 62))
        shown = path[:max(0, k - len(order))]
        if len(shown) > 1:
            d.line([at[v] for v in shown], fill=(184, 69, 47), width=4)
        for text, f, colour, y in lines:
            d.text((600, y), text, font=f, fill=colour, anchor="mm", stroke_width=4, stroke_fill=(11, 11, 11))
        frames.append(img)
    gif(frames, ASSETS / "banner.gif", 170, 1500)
    frames[-1].save(ASSETS / "banner.png")


def glance():
    both = variant_rows("perfect, random among best")
    cards = [("418 910 805 445", "optimal route costs"), ("4.2%", "alpha-beta work vs minimax"),
             (f"{both['provided']['losses']}/{both['provided']['games']}", "MCTS losses, as provided"),
             (f"{both['both changes']['losses']}/{both['both changes']['games']}", "with both changes")]
    steps = ["frontier", "g + h", "min / max", "prune", "select", "simulate", "backpropagate"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" '
           'aria-label="Assignment 3 at a glance: ' + ", ".join(f"{label} {v}" for v, label in cards) + '">',
           "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#fff}.g{fill:#c9a96a}"
           ".card{animation:up .8s ease-out both}.flow{stroke:#c9a96a;stroke-width:2;stroke-dasharray:6 8;fill:none;"
           "animation:run 1s linear infinite}.box{fill:#1d1d1d;stroke:#887149}.glow{animation:pulse 2.4s ease-in-out infinite}"
           "@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}"
           "@keyframes run{to{stroke-dashoffset:-28}}@keyframes pulse{0%,100%{opacity:.45}50%{opacity:1}}"
           "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>",
           '<rect width="1000" height="300" rx="16" fill="#111"/>',
           '<text x="40" y="44" font-size="24" font-weight="bold">Assignment 3 at a glance</text>',
           '<path class="flow" d="M60 115H940"/>']
    for i, name in enumerate(steps):
        x = 40 + i * 134
        out.append(f'<rect class="box glow" style="animation-delay:{i * .3:.1f}s" x="{x}" y="90" width="116" height="50" rx="9"/>'
                   f'<text x="{x + 58}" y="120" font-size="14" text-anchor="middle">{name}</text>')
    for i, (v, label) in enumerate(cards):
        x = 40 + i * 233
        out.append(f'<g class="card" style="animation-delay:{.2 + i * .25:.2f}s"><rect class="box" x="{x}" y="190" width="218" '
                   f'height="82" rx="10"/><text x="{x + 109}" y="230" font-size="{22 if len(v) > 8 else 30}" font-weight="bold" '
                   f'text-anchor="middle" class="g">{v}</text><text x="{x + 109}" y="256" font-size="13" '
                   f'text-anchor="middle">{label}</text></g>')
    out.append("</svg>")
    (ASSETS / "glance.svg").write_text("\n".join(out))


if __name__ == "__main__":
    for step in (race, weights, allpairs, visits, tournaments, budget, depth, banner, glance):
        step()
        print(step.__name__)
