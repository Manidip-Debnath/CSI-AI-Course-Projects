"""Banner, glance card, looping GIFs and PNG charts, from the submitted code and results/."""
import json
import math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle

import followups
import submitted
import style
from style import plt

ROOT = submitted.ROOT
FIG, ANIM, ASSETS = ROOT / "figures", ROOT / "figures/anim", ROOT / "assets"
S = followups.S
R = json.loads((ROOT / "results/followups.json").read_text())
C = json.loads((ROOT / "results/cartpole.json").read_text())
INK, GOLD, GREY, BLUE, RED, GREEN = "#111111", "#a8894e", "#b9b9b9", "#2f6db5", "#b8452f", "#3d8a5f"
NAMES = ["total", "to-go", "baseline", "batch-mean", "discounted"]
LABEL = {"total": "total return", "to-go": "reward-to-go", "baseline": "learned baseline",
         "batch-mean": "batch mean", "discounted": "reward-to-go x gamma^t"}
COLOUR = {"total": "#8a8a8a", "to-go": BLUE, "baseline": "#d9822b", "batch-mean": GREEN, "discounted": "#7b5ea7"}
RC = {"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"], "font.size": 10,
      "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}


def of(variant, key):
    return np.array([r[key] for r in C["runs"] if r["variant"] == variant])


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


def policies():
    """Seed 0 of the three submitted variants, trained on this machine and saved for the animations and playground."""
    path = ROOT / "results/policies.json"
    if not path.exists():
        torch.set_num_threads(1)
        out = {}
        for v in S.VARIANTS:
            net = S.train_reinforce(v, 0)[0]
            out[v] = {k: np.round(p.detach().numpy(), 5).tolist() for k, p in net.state_dict().items()}
        path.write_text(json.dumps(out))
    nets = {}
    for v, weights in json.loads(path.read_text()).items():
        net = S.make_net(2)
        net.load_state_dict({k: torch.tensor(p, dtype=torch.float32) for k, p in weights.items()})
        nets[v] = net
    return nets


def episode(net, seed=3):
    env = S.CartPole(seed=seed)
    state, states, done = env.reset(), [], False
    while not done:
        states.append(state)
        with torch.no_grad():
            action = int(net(torch.as_tensor(state, dtype=torch.float32)).argmax())
        state, _, a, b = env.step(action)
        done = a or b
    states.append(state)
    return np.array(states)


def balance():
    eps = {v: episode(net) for v, net in policies().items()}
    ticks = list(range(0, 200, 4))

    def draw(axes, k):
        t = ticks[k - 1]
        for ax, v in zip(axes, S.VARIANTS):
            states = eps[v]
            i = min(t, len(states) - 1)
            x, theta = states[i][0], states[i][2]
            fell = i == len(states) - 1 and len(states) <= 500 and t >= len(states) - 1
            ax.add_patch(Rectangle((x - .25, 0), .5, .22, color=INK))
            ax.plot([x, x + 1.4 * math.sin(theta)], [.22, .22 + 1.4 * math.cos(theta)], color=RED if fell else GOLD, lw=6,
                    solid_capstyle="round")
            ax.add_patch(Circle((x, .22), .07, color="white", ec=INK, zorder=3))
            ax.axhline(0, color=GREY, lw=1)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-.1, 1.75)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{LABEL[v]}: " + (f"ended at step {len(states) - 1}" if fell else f"step {i}"))

    frames_of(len(ticks), draw, (10, 2.9), 3, "balance", "01_balance.png", 90, keep=20)


def best_baseline():
    values = [.5, .55, .6, .65, .7, .75, .8, .85, .9, .95]
    bs = np.linspace(0, 1, 101)

    def draw(ax, k):
        pi_b = values[k - 1]
        J = float(S.softmax(followups.logits(pi_b)) @ S.P_PAY)
        best = followups.best_constant_baseline(pi_b)
        v = [followups.variance(pi_b, b) for b in bs]
        ax.plot(bs, v, color=INK, lw=2)
        ax.axvline(J, color=RED, lw=2, label=f"expected reward J = {J:.2f}")
        ax.axvline(best, color=GREEN, lw=2, ls="--", label=f"lowest variance at b = {best:.2f}")
        ax.set_ylim(0, max(v) * 1.35)
        ax.set_xlabel("constant baseline b")
        ax.set_ylabel("variance of the one-pull gradient")
        ax.set_title(f"policy pulls arm B with probability {pi_b:.2f}")
        ax.legend(loc="upper center", ncol=2)

    frames_of(len(values), draw, (8, 3.6), 1, "best_baseline", "02_best_baseline.png", 600, keep=9)


def bandit_learners():
    settings = [(.5, 0.0, GREY, "alpha 0.5, b = 0"), (.5, .5, GOLD, "alpha 0.5, b = 0.5"), (10.0, 0.0, RED, "alpha 10, b = 0")]
    curves = []
    for alpha, b, colour, label in settings:
        out = followups.simulate(alpha, b, 20_000, 200, record=tuple(range(1, 201)))
        curves.append(([.5] + [float(out[t].mean()) for t in range(1, 201)], colour, label))

    def draw(ax, k):
        n = math.ceil(201 * k / 24)
        for y, colour, label in curves:
            ax.plot(y[:n], color=colour, lw=2.2, label=label)
        ax.set_xlim(0, 200)
        ax.set_ylim(.45, 1)
        ax.set_xlabel("pulls")
        ax.set_ylabel("mean probability of the better arm")
        ax.legend(loc="center right")

    frames_of(24, draw, (8, 3.5), 1, "bandit_learners", "03_bandit.png", 90)


def alpha_sweep():
    rows = R["step_sizes"]
    x = np.arange(len(rows))

    def draw(ax, k):
        share = k / 20
        ax.bar(x - .2, [100 * r["b0_wrong"] * share for r in rows], .4, color=GREY, label="b = 0")
        ax.bar(x + .2, [100 * r["b05_wrong"] * share for r in rows], .4, color=GOLD, label="b = 0.5")
        ax.set_xticks(x, [f"{r['alpha']:g}" for r in rows])
        ax.set_ylim(0, 45)
        ax.set_xlabel("step size alpha")
        ax.set_ylabel("runs preferring the worse arm, %")
        ax.set_title("100,000 runs of 200 pulls for each bar")
        ax.legend(loc="upper left")

    frames_of(20, draw, (8, 3.5), 1, "alpha_sweep", "04_alpha.png", 80)


def curves():
    data = {v: np.array([r["curve"] for r in C["runs"] if r["variant"] == v]) for v in S.VARIANTS}

    def draw(ax, k):
        n = math.ceil(100 * k / 25)
        x = np.arange(1, n + 1)
        for v in S.VARIANTS:
            lo, mid, hi = np.percentile(data[v][:, :n], [25, 50, 75], axis=0)
            ax.fill_between(x, lo, hi, color=COLOUR[v], alpha=.2, lw=0)
            ax.plot(x, mid, color=COLOUR[v], lw=2.2, label=LABEL[v])
        ax.set_xlim(1, 100)
        ax.set_ylim(0, 520)
        ax.set_xlabel("update (5 episodes each)")
        ax.set_ylabel("episode length")
        ax.set_title(f"{len(data['total'])} seeds each: median and middle half")
        ax.legend(loc="upper left")

    frames_of(25, draw, (8, 3.8), 1, "cartpole_curves", "05_curves.png", 90)


def seeds():
    rng = np.random.default_rng(0)
    jitter = {v: rng.uniform(-.25, .25, len(of(v, "last50"))) for v in NAMES}

    def draw(ax, k):
        for i, v in enumerate(NAMES):
            y = of(v, "last50")
            n = math.ceil(len(y) * k / 20)
            ax.scatter(i + jitter[v][:n], y[:n], s=16, color=COLOUR[v])
            if k == 20:
                ax.plot([i - .35, i + .35], [y.mean()] * 2, color=INK, lw=2.5)
        ax.set_xticks(range(len(NAMES)), [LABEL[v].replace(" x ", "\nx ") for v in NAMES])
        ax.set_ylim(0, 520)
        ax.set_ylabel("mean length, last 50 episodes")
        ax.set_title("one dot per seed, line at the mean")

    frames_of(20, draw, (8.5, 3.8), 1, "cartpole_seeds", "06_seeds.png", 90)


def weights():
    names = ["to-go", "batch-mean", "baseline"]
    keys = [("w_mean", "mean of the weights"), ("w_std", "standard deviation"), ("w_rms", "root mean square")]

    def draw(axes, k):
        for ax, (key, title) in zip(axes, keys):
            values = [np.median(of(v, key)) for v in names]
            ax.bar([LABEL[v].replace(" ", "\n") for v in names], [x * k / 16 for x in values], color=[COLOUR[v] for v in names])
            ax.set_ylim(0, max(np.median(of("to-go", "w_rms")), 1) * 1.15)
            ax.set_title(title)

    frames_of(16, draw, (9.5, 3.2), 3, "weights", "07_weights.png", 90)


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def banner():
    """OU logos stay still; under the title the learned-baseline policy balances the pole."""
    top = Image.open(ASSETS / "ou_logos.png").convert("RGB")
    states = episode(policies()["baseline"])
    lines = [("Policy Gradients: Bandit to CartPole", font(30, True), (255, 255, 255), 318),
             ("REINFORCE  |  baselines  |  variance  |  group advantages", font(18, True), (201, 169, 106), 352),
             ("Oakland University student course project  -  AI course, Assignment 6  -  Manidip Debnath", font(14, True),
              (200, 200, 200), 462)]
    frames = []
    for i in range(0, min(len(states), 240), 5):
        img = Image.new("RGB", (1200, 480), (11, 11, 11))
        img.paste(top, (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 282, 1200, 285], fill=(136, 113, 73))
        for text, f, colour, ly in lines:
            d.text((600, ly), text, font=f, fill=colour, anchor="mm")
        x, theta = states[i][0], states[i][2]
        cx = 600 + x * 160
        d.line([(200, 442), (1000, 442)], fill=(90, 90, 90), width=2)
        d.rectangle([cx - 30, 426, cx + 30, 442], fill=(235, 235, 235))
        d.line([(cx, 428), (cx + 55 * math.sin(theta), 428 - 55 * math.cos(theta))], fill=(201, 169, 106), width=7)
        frames.append(img)
    gif(frames, ASSETS / "banner.gif", 100, 800)
    frames[len(frames) // 2].save(ASSETS / "banner.png")


def glance():
    solved = np.mean(of("baseline", "last50") >= 400)
    best = followups.best_constant_baseline(.9)
    cards = [(f"{of('baseline', 'last50').mean():.0f}", f"mean length, learned baseline, {len(of('baseline', 'last50'))} seeds"),
             (f"{of('total', 'last50').mean():.0f}", "mean length, total return"),
             (f"{best:.2f} vs 0.58", "best baseline vs J at pi(B) 0.9"),
             ("0.75 = 3/4", "group-mean gradient scale, K 4")]
    steps = ["state", "policy", "sample", "reward", "return", "weight", "ascend"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" '
           'aria-label="Assignment 6 at a glance: ' + ", ".join(f"{label} {v}" for v, label in cards) + '">',
           "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#fff}.g{fill:#c9a96a}"
           ".card{animation:up .8s ease-out both}.flow{stroke:#c9a96a;stroke-width:2;stroke-dasharray:6 8;fill:none;"
           "animation:run 1s linear infinite}.box{fill:#1d1d1d;stroke:#887149}.glow{animation:pulse 2.4s ease-in-out infinite}"
           "@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}"
           "@keyframes run{to{stroke-dashoffset:-28}}@keyframes pulse{0%,100%{opacity:.45}50%{opacity:1}}"
           "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>",
           '<rect width="1000" height="300" rx="16" fill="#111"/>',
           '<text x="40" y="44" font-size="24" font-weight="bold">Assignment 6 at a glance</text>',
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
    FIG.mkdir(exist_ok=True)
    ANIM.mkdir(exist_ok=True)
    for step in (balance, best_baseline, bandit_learners, alpha_sweep, curves, seeds, weights, banner, glance):
        step()
        print(step.__name__, flush=True)
