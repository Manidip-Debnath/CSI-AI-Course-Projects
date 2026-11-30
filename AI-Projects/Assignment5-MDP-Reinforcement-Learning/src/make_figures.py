"""Banner, glance card, looping GIFs and PNG charts, from the submitted code and results/."""
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from matplotlib.patches import Rectangle

import followups
import submitted
import style
from style import plt

ROOT = submitted.ROOT
FIG, ANIM, ASSETS = ROOT / "figures", ROOT / "figures/anim", ROOT / "assets"
S = followups.S
R = json.loads((ROOT / "results/followups.json").read_text())
G, START = followups.G, followups.START
INK, GOLD, GREY, BLUE, RED, GREEN = "#111111", "#a8894e", "#b9b9b9", "#2f6db5", "#b8452f", "#3d8a5f"
RC = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 10,
      "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
STEP = {0: (0, -.32), 1: (.32, 0), 2: (0, .32), 3: (-.32, 0)}


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def gif(frames, path, step=110, hold=2200):
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=[step] * (len(pal) - 1) + [hold], loop=0,
                optimize=True)


def frames_of(n, draw, size=(8, 3.8), cols=1, name=None, png=None, step=110, keep=None):
    """keep: which frame (1-based) to save as the still PNG; the last one by default."""
    out = []
    with plt.rc_context(RC):
        for k in range(1, n + 1):
            fig, ax = plt.subplots(1, cols, figsize=size, dpi=110)
            draw(ax, k)
            fig.tight_layout()
            out.append(grab(fig))
            if k == (keep or n) and png:
                fig.savefig(FIG / png, dpi=180)
            plt.close(fig)
    gif(out, ANIM / f"{name}.gif", step)


def board(ax, V=None, policy=None, robot=None, title=""):
    cmap = plt.get_cmap("RdYlGn")
    for r, c in S.CELLS:
        cell = (r, c)
        if cell == S.DOCK:
            colour, label = GREEN, "dock +1"
        elif cell in S.CLIFF:
            colour, label = INK, "cliff -1"
        else:
            colour = "#f4efe2" if V is None else cmap(.5 + V[S.index(cell)] / 2.2)
            label = "S" if cell == S.START and V is None else ""
        ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, facecolor=colour, edgecolor="white", lw=2))
        if label:
            ax.text(c, r, label, ha="center", va="center", color="white" if label != "S" else INK, fontsize=10)
        if not S.is_terminal(cell):
            if V is not None:
                ax.text(c, r + .34, f"{V[S.index(cell)]:.2f}", ha="center", va="center", fontsize=9)
            if policy is not None:
                dx, dy = STEP[int(policy[S.index(cell)])]
                ax.annotate("", (c + dx * .8, r + dy * .8 - .06), (c - dx * .8, r - dy * .8 - .06),
                            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    if robot is not None:
        ax.plot([robot[1]], [robot[0]], "o", ms=26, color=GOLD, mec=INK, mew=2)
    ax.set_xlim(-.5, S.COLS - .5)
    ax.set_ylim(S.ROWS - .5, -.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)


V_STAR = followups.V_STAR
PI = np.argmax(followups.PI_STAR, axis=1)


def walk():
    """Real episodes of the best policy in the course's environment (separate seeds)."""
    env = S.LedgeWorld(S.SLIP, 4)
    steps = []
    for episode in range(1, 5):
        s = env.reset()
        steps.append((episode, S.CELLS[s], "start"))
        for _ in range(30):
            a = int(PI[s])
            s2, _, done = env.step(a)
            slipped = S.CELLS[s2] != S.move(S.CELLS[s], a)
            s = s2
            steps.append((episode, S.CELLS[s], "slipped" if slipped else ""))
            if done:
                break

    def draw(ax, k):
        episode, cell, note = steps[k - 1]
        board(ax, V_STAR, PI, cell, f"best policy, episode {episode} {'- ' + note if note else ''}")

    frames_of(len(steps), draw, (7, 4), 1, "robot_walk", "01_robot_walk.png", 300, keep=3)


def value_iteration():
    V, snaps = np.zeros(S.N_STATES), []
    for k in range(1, 23):
        Q = S.q_from_v(S.P, S.R, V, G)
        V = Q.max(axis=1)
        snaps.append((k, V.copy(), Q.argmax(axis=1)))

    def draw(ax, k):
        sweep, V_k, pi = snaps[k - 1]
        board(ax, V_k, pi, title=f"value iteration, sweep {sweep}:  V(S) = {V_k[START]:.4f}")

    frames_of(len(snaps), draw, (7, 4), 1, "value_iteration", "02_value_iteration.png", 320)


def slip():
    slips = [0, .01, .02, .03, .04, .045, .05, .06, .08, .1, .15, .2, .3]

    def draw(ax, k):
        x = slips[k - 1]
        P, Rw = S.build_model(x)
        V = S.value_iteration(P, Rw, G)[0]
        pi = S.q_from_v(P, Rw, V, G).argmax(axis=1)
        board(ax, V, pi, title=f"slip {x:.3f}:  from S go {S.ACTIONS[int(pi[START])]},  V*(S) = {V[START]:.3f}")

    frames_of(len(slips), draw, (7, 4), 1, "slip_sweep", "03_slip.png", 600, keep=10)


def coupling():
    c = R["coupling"]
    x = np.arange(4)

    def draw(ax, k):
        share = k / 20
        ax.bar(x - .2, np.array(c["slip_rate_shared"]) * 100 * share, .4, color=RED, label="same seed (course TD cells)")
        ax.bar(x + .2, np.array(c["slip_rate_separate"]) * 100 * share, .4, color=GREEN, label="separate seeds")
        ax.axhline(10, color=INK, ls="--", lw=1.2, label="the world as specified: 10%")
        ax.set_xticks(x, ["up", "right", "down", "left"])
        ax.set_ylim(0, 45)
        ax.set_ylabel("how often the move slips, %")
        ax.set_title("random policy, 200,000 steps: which intended move slips?")
        ax.legend(loc="upper left")

    frames_of(20, draw, (8, 3.8), 1, "seed_coupling", "04_seed_coupling.png", 80)


def td_curves():
    """V(S) estimated by TD(0), alpha 0.01, averaged over 20 seeds, with shared and with separate seeds."""
    curves = {}
    for shared in (True, False):
        runs = [S.td_evaluate(S.LedgeWorld(S.SLIP, seed), S.pi_random, 3000, .01, G, followups.agent_rng(seed, shared))[1]
                for seed in range(20)]
        curves[shared] = np.mean([h[:, START] for h in runs], axis=0)
    true, other = R["coupling"]["true_value"], R["coupling"]["coupled_world_value"]

    def draw(ax, k):
        n = math.ceil(3000 * k / 24)
        ax.plot(curves[True][:n], color=RED, lw=2, label="TD, same seed")
        ax.plot(curves[False][:n], color=GREEN, lw=2, label="TD, separate seeds")
        ax.axhline(true, color=INK, ls="--", label=f"exact value, true world {true:.3f}")
        ax.axhline(other, color=RED, ls=":", label=f"exact value, left-only-slips world {other:.3f}")
        ax.set_xlim(0, 3000)
        ax.set_ylim(-.72, .02)
        ax.set_xlabel("episode")
        ax.set_ylabel("estimate of V(S)")
        ax.set_title("same code, same step size: the shared seed converges to the wrong number")
        ax.legend(loc="upper right")

    frames_of(24, draw, (8.5, 3.9), 1, "td_bias", "05_td_bias.png", 100)


def step_sizes():
    names = followups.ALPHAS
    values = [R["step_sizes"][n]["mean"][2] for n in names]
    sds = [R["step_sizes"][n]["sd_at_3000"] for n in names]

    def draw(ax, k):
        ax.bar(names, [v * k / 16 for v in values], yerr=[s * k / 16 for s in sds], capsize=4,
               color=[GREY, GREY, GREY, GOLD, GOLD])
        ax.set_ylim(0, .2)
        ax.set_ylabel("RMS error of V after 3000 episodes")
        ax.set_title("TD(0), 100 seeds each (gold: decaying step sizes)")

    frames_of(16, draw, (8, 3.6), 1, "step_sizes", "06_step_sizes.png", 90)


def exploration():
    names = ["0.0", "0.05", "0.1", "0.3", "1.0"]
    rows = [R["exploration"][n] for n in names]

    def draw(axes, k):
        share = k / 20
        axes[0].bar(names, [100 * r["reach_best_route"] * share for r in rows], color=GOLD)
        axes[0].set_ylim(0, 108)
        axes[0].set_title("runs whose greedy policy scores 0.5416+, %")
        axes[1].bar(names, [r["mean_late_return"] * share for r in rows], color=BLUE)
        axes[1].axhline(0, color=INK, lw=.8)
        axes[1].set_ylim(-.7, .6)
        axes[1].set_title("return while training (last 1000 episodes)")
        for ax in axes:
            ax.set_xlabel("epsilon")

    frames_of(20, draw, (9, 3.4), 2, "exploration", "07_exploration.png", 80)


def sarsa():
    d = R["sarsa"]
    gaps = np.array(d["gaps"])
    bins = np.linspace(gaps.min(), gaps.max(), 31)
    top = np.histogram(gaps, bins)[0].max()

    def draw(ax, k):
        n = math.ceil(len(gaps) * k / 20)
        ax.hist(gaps[:n], bins, color=GREY)
        ax.axvline(0, color=INK, lw=1.2, label="no difference")
        ax.axvline(d["mean_gap"], color=RED, lw=2.5, label=f"mean gap {d['mean_gap']:.4f}")
        ax.set_ylim(0, top * 1.25)
        ax.set_yticks([])
        ax.set_xlabel("training return: Q-learning minus SARSA, same seed pair")
        ax.set_title(f"{n} of {len(gaps)} seeds")
        ax.legend()

    frames_of(20, draw, (8, 3.5), 1, "sarsa_gap", "08_sarsa.png", 110)


def learning():
    """The greedy policy while the submitted Q-learning is still training."""
    stops = [10, 25, 50, 100, 200, 400, 800, 1500, 3000, 5000]

    def draw(ax, k):
        n = stops[k - 1]
        Q = S.q_learning(S.LedgeWorld(S.SLIP, 3), n, .1, G, .1, followups.agent_rng(3))[0]
        board(ax, Q.max(axis=1), Q.argmax(axis=1),
              title=f"Q-learning after {n} episodes: policy worth {followups.learned_value(Q):.4f} (best 0.5452)")

    frames_of(len(stops), draw, (7, 4), 1, "q_learning", "09_q_learning.png", 800)


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def banner():
    """OU logos stay still; under the title the robot walks a real episode along the ledge."""
    top = Image.open(ASSETS / "ou_logos.png").convert("RGB")
    env = S.LedgeWorld(S.SLIP, 4)
    s = env.reset()
    path = [S.CELLS[s]]
    for _ in range(40):
        s, _, done = env.step(int(PI[s]))
        path.append(S.CELLS[s])
        if done:
            break
    lines = [("Planning and Learning on a Slippery Ledge", font(30, True), (255, 255, 255), 318),
             ("MDPs  |  value iteration  |  TD  |  Q-learning", font(18, True), (201, 169, 106), 352),
             ("Oakland University student course project  -  AI course, Assignment 5  -  Manidip Debnath", font(14, True),
              (200, 200, 200), 442)]
    xy = lambda cell: (450 + cell[1] * 75, 382 + cell[0] * 18)
    frames = []
    for cell in path:
        img = Image.new("RGB", (1200, 460), (11, 11, 11))
        img.paste(top, (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 282, 1200, 285], fill=(136, 113, 73))
        for text, f, colour, ly in lines:
            d.text((600, ly), text, font=f, fill=colour, anchor="mm")
        for r, c in S.CELLS:
            x, y = xy((r, c))
            fill = (61, 138, 95) if (r, c) == S.DOCK else (150, 55, 40) if (r, c) in S.CLIFF else (45, 45, 45)
            d.rectangle([x - 36, y - 8, x + 36, y + 8], fill=fill)
        x, y = xy(cell)
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(235, 196, 110), outline=(255, 255, 255), width=2)
        frames.append(img)
    gif(frames, ASSETS / "banner.gif", 320, 1500)
    frames[-1].save(ASSETS / "banner.png")


def glance():
    c = R["coupling"]
    cards = [(f"{R['v_star']:.4f}", "best value at S, 22 sweeps"), (f"{R['crossovers']['slip_up_beats_right_at_S']:.3f}", "slip where the route flips"),
             (f"{100 * c['slip_rate_shared'][3]:.0f}% / 0%", "slip: left / other moves, same seed"),
             (f"{100 * R['exploration']['0.1']['reach_best_route']:.1f}%", "Q-learning runs scoring 0.5416+")]
    steps = ["state", "action", "slip", "reward", "backup", "learn", "act"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" '
           'aria-label="Assignment 5 at a glance: ' + ", ".join(f"{label} {v}" for v, label in cards) + '">',
           "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#fff}.g{fill:#c9a96a}"
           ".card{animation:up .8s ease-out both}.flow{stroke:#c9a96a;stroke-width:2;stroke-dasharray:6 8;fill:none;"
           "animation:run 1s linear infinite}.box{fill:#1d1d1d;stroke:#887149}.glow{animation:pulse 2.4s ease-in-out infinite}"
           "@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}"
           "@keyframes run{to{stroke-dashoffset:-28}}@keyframes pulse{0%,100%{opacity:.45}50%{opacity:1}}"
           "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>",
           '<rect width="1000" height="300" rx="16" fill="#111"/>',
           '<text x="40" y="44" font-size="24" font-weight="bold">Assignment 5 at a glance</text>',
           '<path class="flow" d="M60 115H940"/>']
    for i, name in enumerate(steps):
        x = 40 + i * 134
        out.append(f'<rect class="box glow" style="animation-delay:{i * .3:.1f}s" x="{x}" y="90" width="116" height="50" rx="9"/>'
                   f'<text x="{x + 58}" y="120" font-size="14" text-anchor="middle">{name}</text>')
    for i, (v, label) in enumerate(cards):
        x = 40 + i * 233
        out.append(f'<g class="card" style="animation-delay:{.2 + i * .25:.2f}s"><rect class="box" x="{x}" y="190" width="218" '
                   f'height="82" rx="10"/><text x="{x + 109}" y="230" font-size="30" font-weight="bold" '
                   f'text-anchor="middle" class="g">{v}</text><text x="{x + 109}" y="256" font-size="13" '
                   f'text-anchor="middle">{label}</text></g>')
    out.append("</svg>")
    (ASSETS / "glance.svg").write_text("\n".join(out))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    ANIM.mkdir(exist_ok=True)
    for step in (walk, value_iteration, slip, coupling, td_curves, step_sizes, exploration, sarsa, learning, banner, glance):
        step()
        print(step.__name__, flush=True)
