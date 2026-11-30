"""Banner, glance card, looping GIFs and PNG charts, from the submitted code and results/."""
import json
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

import followups
import submitted
import style
from style import plt

ROOT = submitted.ROOT
FIG, ANIM, ASSETS = ROOT / "figures", ROOT / "figures/anim", ROOT / "assets"
S = followups.S
R = json.loads((ROOT / "results/followups.json").read_text())
P, L, U, UF, T = S.P_DEMAND, S.L_FORECAST, S.U_BAKERY, S.U_FRAUD, followups.T_STAR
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


def bakery():
    lows = np.round(np.arange(0.05, 0.951, 0.05), 2)

    def draw(axes, k):
        low = lows[k - 1]
        belief = np.array([low, (1 - low) * 5 / 7, (1 - low) * 2 / 7])
        eu = S.expected_utilities(belief, U)
        axes[0].bar(["low", "medium", "high"], belief, color=GREY)
        axes[0].set_ylim(0, 1)
        axes[0].set_title(f"belief about demand, P(low) = {low:.2f}")
        best = int(np.argmax(eu))
        bars = axes[1].bar(["bake 100", "bake 200", "bake 300"], eu, color=[GOLD if i == best else GREY for i in range(3)])
        axes[1].bar_label(bars, fmt="%.0f", padding=2)
        axes[1].set_ylim(-80, 700)
        axes[1].axhline(0, color=INK, lw=.8)
        axes[1].set_title("expected profit, dollars (gold = MEU choice)")

    frames_of(len(lows), draw, (9, 3.4), 2, "bakery_belief", "01_bakery_belief.png", 350, keep=6)


def forecast():
    curve = R["forecast"]["curve"]
    q = [c["q"] for c in curve]
    right, wrong = [c["right_model"] for c in curve], [c["wrong_model"] for c in curve]

    def draw(ax, k):
        n = math.ceil(len(q) * k / 24)
        ax.plot(q[:n], right[:n], color=INK, lw=2, label="agent knows the true accuracy")
        ax.plot(q[:n], wrong[:n], color=RED, lw=2, label="agent assumes the submitted record")
        ax.axhline(0, color=GREY, lw=.8)
        ax.axhline(S.FORECAST_PRICE, color=GOLD, ls="--", label="price, 30 dollars")
        ax.set_xlim(.33, 1)
        ax.set_ylim(-95, 130)
        ax.set_xlabel("true forecast accuracy")
        ax.set_ylabel("value over acting now, dollars/day")
        ax.legend(loc="upper left")

    frames_of(24, draw, (8, 3.8), 1, "forecast_value", "02_forecast_value.png", 90)


def threshold():
    s, y = S.make_transactions()
    ts = np.linspace(0, 1, 201)
    values = np.array([S.average_utility(t, s, y, UF) for t in ts])
    stops = [0, .02, .05, .1, .15, .2, .3, .4, .5, .65, .8, 1]

    def draw(ax, k):
        t = stops[k - 1]
        ax.plot(ts, values, color=INK, lw=1.8)
        ax.axvline(T, color=GREEN, ls="--", label=f"t* = {T:.2f}")
        v = S.average_utility(t, s, y, UF)
        ax.plot([t], [v], "o", ms=11, color=RED)
        ax.set_title(f"block when score > {t:.2f}: {v:.2f} dollars per transaction")
        ax.set_xlabel("threshold")
        ax.set_ylabel("average utility, dollars")
        ax.legend(loc="lower right")

    frames_of(len(stops), draw, (8, 3.6), 1, "threshold_sweep", "03_threshold.png", 550, keep=4)


def seeds():
    d = R["fraud_seeds"]
    gains = np.array(d["gains"])
    bins = np.linspace(gains.min(), gains.max(), 31)
    top = np.histogram(gains, bins)[0].max()

    def draw(ax, k):
        n = math.ceil(len(gains) * k / 20)
        ax.hist(gains[:n], bins, color=GREY)
        ax.axvline(d["gain_seed0"], color=RED, lw=2.5, label=f"submitted sample: {d['gain_seed0']:,.0f}")
        ax.axvline(d["expected_gain"], color=INK, lw=2, ls="--", label=f"expected: {d['expected_gain']:,.0f}")
        ax.set_ylim(0, top * 1.25)
        ax.set_title(f"saving of t* over 0.5 per 10,000 transactions, {n:,} samples")
        ax.set_xlabel("dollars")
        ax.set_yticks([])
        ax.legend(loc="upper right")

    frames_of(20, draw, (8, 3.6), 1, "fraud_seeds", "04_fraud_seeds.png", 110)


def calibration():
    rows = R["miscalibration"]
    names = [r["scores"] for r in rows]
    y = np.arange(len(rows))

    def draw(ax, k):
        share = k / 20
        for off, key, colour, label in [(-.27, "half", GREY, "threshold 0.5"), (0, "t_star", RED, "threshold t* on raw scores"),
                                        (.27, "recalibrated", GOLD, "t* after recalibration")]:
            ax.barh(y + off, [-r[key] * share for r in rows], .26, color=colour, label=label)
        ax.axvline(-rows[0]["best"], color=INK, ls=":", lw=1.2, label="best possible")
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, 17)
        ax.set_xlabel("expected loss per transaction, dollars (shorter is better)")
        ax.legend(loc="lower right")

    frames_of(20, draw, (8.5, 4.4), 1, "miscalibration", "05_miscalibration.png", 70)


def insurance():
    plan = R["insurance"][1]
    wealth = np.geomspace(8_500, 60_000, 200)

    def draw(ax, k):
        n = math.ceil(len(wealth) * k / 20)
        for name, colour in [("linear", GREY), ("square root", BLUE), ("ln (submitted)", INK), ("-1/x", RED)]:
            ax.plot(wealth[:n], [followups.max_price(w, plan["loss"], plan["p"], name) for w in wealth[:n]],
                    color=colour, lw=2, label=name)
        ax.axhline(plan["price"], color=GOLD, ls="--", label=f"price {plan['price']}")
        ax.set_xscale("log")
        ax.set_xticks([10_000, 20_000, 40_000], ["10,000", "20,000", "40,000"])
        ax.minorticks_off()
        ax.set_xlim(8_500, 60_000)
        ax.set_ylim(100, 800)
        ax.set_xlabel("savings, dollars")
        ax.set_ylabel("most worth paying, dollars")
        ax.set_title("car insurance: buy only where a curve is above the price")
        ax.legend(ncol=2)

    frames_of(20, draw, (8, 3.9), 1, "insurance", "06_insurance.png", 90)


def car():
    ps = np.round(np.concatenate([np.arange(.001, .0205, .0015), np.arange(.022, .121, .006)]), 4)
    grid = np.linspace(0, .12, 400)
    voi = [S.value_of_information(np.array([p, 1 - p]), S.L_CAM, S.U_CAR) for p in grid]

    def draw(axes, k):
        p = ps[k - 1]
        belief = np.array([p, 1 - p])
        eu = S.expected_utilities(belief, S.U_CAR)
        action = ["BRAKE", "keep going"][S.best_action(belief, S.U_CAR)[0]]
        bars = axes[0].bar(["brake", "keep going"], -eu, color=[GOLD if action == "BRAKE" else GREY,
                                                               GOLD if action != "BRAKE" else GREY])
        axes[0].bar_label(bars, fmt="%.1f", padding=2)
        axes[0].set_ylim(0, 68)
        axes[0].set_title(f"P(steps out) = {p:.3f}: {action}")
        axes[0].set_ylabel("expected cost")
        axes[1].plot(grid, voi, color=INK, lw=1.8)
        axes[1].plot([p], [S.value_of_information(belief, S.L_CAM, S.U_CAR)], "o", ms=10, color=RED)
        axes[1].axvline(S.threshold(S.U_CAR), color=GREEN, ls="--")
        axes[1].set_title("value of the camera (green: threshold)")
        axes[1].set_xlabel("P(steps out)")

    frames_of(len(ps), draw, (9, 3.4), 2, "car_camera", "07_car_camera.png", 260, keep=7)


def font(size, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size)


def banner():
    """OU logos stay still; the average-utility curve of the fraud rule draws itself behind the title."""
    top = Image.open(ASSETS / "ou_logos.png").convert("RGB")
    s, y = S.make_transactions()
    ts = np.linspace(0, 1, 101)
    v = np.array([S.average_utility(t, s, y, UF) for t in ts])
    pts = [(30 + t * 1140, 435 - (x - v.min()) / (v.max() - v.min()) * 135) for t, x in zip(ts, v)]
    lines = [("Deciding Under Uncertainty", font(34, True), (255, 255, 255), 332),
             ("expected utility  |  Bayes  |  value of information  |  risk", font(18, True), (201, 169, 106), 372),
             ("Oakland University student course project  -  AI course, Assignment 4  -  Manidip Debnath", font(14, True),
              (200, 200, 200), 406)]
    frames = []
    for k in range(4, 102, 4):
        img = Image.new("RGB", (1200, 450), (11, 11, 11))
        img.paste(top, (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 282, 1200, 285], fill=(136, 113, 73))
        d.line(pts[:k], fill=(120, 100, 62), width=3)
        x, yy = pts[k - 1]
        d.ellipse([x - 7, yy - 7, x + 7, yy + 7], fill=(184, 69, 47))
        for text, f, colour, ly in lines:
            d.text((600, ly), text, font=f, fill=colour, anchor="mm", stroke_width=4, stroke_fill=(11, 11, 11))
        frames.append(img)
    gif(frames, ASSETS / "banner.gif", 130, 1500)
    frames[-1].save(ASSETS / "banner.png")


def glance():
    d = R["fraud_seeds"]
    cards = [("bake 200", "best action, 450 dollars"), ("22 vs 30", "forecast value vs price"),
             (f"t* = {R['t_star']:.1f}", "block threshold, not 0.5"), (f"{d['expected_gain'] / 1000:.0f}k", "expected saving per 10,000")]
    steps = ["belief", "evidence", "Bayes", "utility", "average", "max", "act"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" '
           'aria-label="Assignment 4 at a glance: ' + ", ".join(f"{label} {v}" for v, label in cards) + '">',
           "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#fff}.g{fill:#c9a96a}"
           ".card{animation:up .8s ease-out both}.flow{stroke:#c9a96a;stroke-width:2;stroke-dasharray:6 8;fill:none;"
           "animation:run 1s linear infinite}.box{fill:#1d1d1d;stroke:#887149}.glow{animation:pulse 2.4s ease-in-out infinite}"
           "@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}"
           "@keyframes run{to{stroke-dashoffset:-28}}@keyframes pulse{0%,100%{opacity:.45}50%{opacity:1}}"
           "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>",
           '<rect width="1000" height="300" rx="16" fill="#111"/>',
           '<text x="40" y="44" font-size="24" font-weight="bold">Assignment 4 at a glance</text>',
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
    for step in (bakery, forecast, threshold, seeds, calibration, insurance, car, banner, glance):
        step()
        print(step.__name__)
