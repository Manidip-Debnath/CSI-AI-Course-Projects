"""Charts (PNG for report and slides, looping GIF for the pages) drawn from results/. Also the banner."""
import json
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

import model as submitted
import style
from style import plt

ROOT = style.ROOT
FIG, ANIM = ROOT / "figures", ROOT / "figures/anim"
R = json.loads((ROOT / "results/runs.json").read_text())
C = json.loads((ROOT / "results/checks.json").read_text())
INK, GOLD, BLUE, GREY, RED = "#111111", "#a8894e", "#2f6db5", "#9a9a9a", "#b8452f"
N = 24


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def gif(frames, path, step=110, hold=2200):
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=[step] * (len(pal) - 1) + [hold], loop=0, optimize=True)


def chart(name, draw):
    """draw(ax, share) with share going from 0 to 1; the finished chart is also saved as PNG."""
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}):
        frames = []
        for k in range(1, N + 1):
            fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
            draw(ax, k / N)
            fig.tight_layout()
            frames.append(grab(fig))
            if k == N:
                fig.savefig(FIG / f"{name}.png", dpi=180)
            plt.close(fig)
        gif(frames, ANIM / f"{name}.gif")


def curves(names, labels, colours, title, key="val", x="share", ylim=(0.6, 2.5)):
    def draw(ax, share):
        for name, label, colour in zip(names, labels, colours):
            c = R["curves"][name]
            xs = np.array(c["step"]) / (c["step"][-1] if x == "share" else 1)
            limit = share * xs[-1]
            keep = xs <= limit
            px = np.append(xs[keep], limit)
            py = np.append(np.array(c[key])[keep], np.interp(limit, xs, c[key]))
            ax.plot(px, py, color=colour, lw=2, label=label)
            ax.plot(px[-1], py[-1], "o", color=colour)
        ax.set_xlim(0, 1.02 if x == "share" else max(R["curves"][n]["step"][-1] for n in names) * 1.02)
        ax.set_ylim(*ylim)
        ax.set_xlabel("share of the run's compute" if x == "share" else "training step")
        ax.set_ylabel("loss (nats per character)")
        ax.set_title(title)
        ax.legend()
    return draw


def bars(names, values, title, colours, ylim, fmt="{:.4f}", rotate=0):
    def draw(ax, share):
        ax.bar(range(len(values)), [ylim[0] + (v - ylim[0]) * share for v in values], color=colours)
        ax.set_xticks(range(len(values)), names, rotation=rotate, ha="right" if rotate else "center")
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_ylabel(f"loss in nats per character (axis starts at {ylim[0]})")
        if share == 1:
            for i, v in enumerate(values):
                ax.text(i, v + (ylim[1] - ylim[0]) * .015, fmt.format(v), ha="center", fontsize=8)
    return draw


def window_chart(ax, share):
    w = R["window"]
    windows = [32, 64, 128, 256]
    for (name, vals), colour, shift in zip(list(w.items())[:2], [INK, GOLD], [-.2, .2]):
        for i, v in enumerate(vals):
            if v is not None:
                h = .6 + (v - .6) * share
                ax.bar(i + shift, h - .6, .38, bottom=.6, color=colour, label=name if i == 0 else None)
                if share == 1:
                    ax.text(i + shift, v + .005, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(4), [f"scored on {x}" for x in windows])
    ax.set_ylim(.6, .98)
    ax.set_title("Same window, no gain: the longer context only helps its own score")
    ax.set_ylabel("loss (lower is better)")
    ax.legend()


def rope_chart(ax, share):
    groups = [("35% budget\nlearned", R["rope35"]["learned"], INK), ("35% budget\nRoPE", R["rope35"]["rope"], GOLD),
              ("full budget\nlearned", R["ropefull"]["learned"], INK), ("full budget\nRoPE", R["ropefull"]["rope"], GOLD)]
    shown = int(np.ceil(share * 12))
    n = 0
    for i, (_, vals, colour) in enumerate(groups):
        for j, v in enumerate(vals):
            n += 1
            if n <= shown:
                ax.plot(i + (j - 1) * .1, v, "o", ms=9, color=colour)
        if n <= shown:
            ax.hlines(np.mean(vals), i - .25, i + .25, color=colour)
    ax.set_xticks(range(4), [g[0] for g in groups])
    ax.set_xlim(-.5, 3.5)
    ax.set_ylim(.69, .87)
    ax.set_title("RoPE wins the short runs and loses the long ones (3 seeds each)")
    ax.set_ylabel("loss (lower is better)")


def schedule(ax, share):
    get_lr = submitted.load()["get_lr"]
    steps = np.linspace(0, 14715, 600)
    lr = [get_lr(int(s), 3e-3, 3e-4, 100, 14715) for s in steps]
    n = max(2, int(share * len(steps)))
    ax.plot(steps[:n], lr[:n], color=GOLD, lw=2.5)
    ax.plot(steps[n - 1], lr[n - 1], "o", color=INK)
    ax.set_xlim(0, 15000)
    ax.set_ylim(0, 3.3e-3)
    ax.set_title("Learning rate of the final run: warm-up, then cosine decay")
    ax.set_xlabel("training step")


def mono(size, bold=False):
    name = "DejaVu Sans Mono" if not bold else "DejaVu Sans"
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family=name, weight="bold" if bold else "normal")), size)


def typing():
    """The saved sample of the final model, typed out."""
    full = R["sample"].split("\n")[0]
    f, small = mono(19), mono(14)
    frames = []
    for k in list(range(0, len(full), 5)) + [len(full)]:
        img = Image.new("RGB", (960, 250), (13, 13, 13))
        d = ImageDraw.Draw(img)
        d.text((28, 18), "saved output of the final model  |  prompt: Once upon a time  |  temperature 0.8", font=small, fill=(168, 137, 78))
        lines = textwrap.wrap(full[:k], 78) or [""]
        for i, line in enumerate(lines):
            d.text((28, 56 + i * 28), line, font=f, fill=(235, 235, 235))
        cx = 28 + d.textlength(lines[-1], font=f) + 3
        d.rectangle([cx, 56 + (len(lines) - 1) * 28 + 2, cx + 9, 56 + (len(lines) - 1) * 28 + 22], fill=(201, 169, 106))
        frames.append(img)
    gif(frames, ANIM / "typing.gif", 90, 3500)


def banner(logo_banner):
    """OU logos stay still; the logged validation-loss curves of the full-budget runs draw behind the title."""
    top = Image.open(logo_banner).convert("RGB").crop((0, 0, 1600, 380)).resize((1200, 285), Image.LANCZOS)
    bold = lambda s: mono(s, True)
    lines = [("Build and Pre-train Your Own GPT", bold(36), (255, 255, 255), 332),
             ("nanoGPT-style  |  TinyStories  |  claim checks", bold(18), (201, 169, 106), 372),
             ("Oakland University student course project  -  AI course, Assignment 2  -  Manidip Debnath", bold(14), (200, 200, 200), 406)]
    names = ["T128 bs32", "T256 bs16", "T256 bs8", "T256 bs16 lr4e-3", "T384 bs8", "T512 bs8", "T256 bs8 d192", "T256 bs8 drop0.1"]
    frames = []
    for k in range(1, 41):
        img = Image.new("RGB", (1200, 450), (11, 11, 11))
        img.paste(top, (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 282, 1200, 285], fill=(136, 113, 73))
        for j, name in enumerate(names):
            c = R["curves"][name]
            xs = np.array(c["step"]) / c["step"][-1]
            grid = np.linspace(0, k / 40, 90)
            val = np.interp(grid, xs, c["val"])
            pts = [(20 + g * 1160, 449 - (np.log(v) - np.log(.65)) / (np.log(4.7) - np.log(.65)) * 148) for g, v in zip(grid, val)]
            colour = (120, 100, 62) if j % 2 == 0 else (58, 96, 140)
            d.line(pts, fill=colour, width=2)
            d.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4], fill=tuple(min(255, v * 2) for v in colour))
        for text, font, colour, y in lines:
            d.text((600, y), text, font=font, fill=colour, anchor="mm", stroke_width=4, stroke_fill=(11, 11, 11))
        frames.append(img)
    gif(frames, ROOT / "assets/banner.gif", 110, 1500)
    frames[-1].save(ROOT / "assets/banner.png")


def glance():
    f = R["final"]
    cards = [("0.7016", "final loss, nats/char"), ("2.02", "perplexity"), ("838,400", "parameters"), ("1.99e14", "training FLOPs")]
    head = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 300" width="1000" height="300" role="img" '
            'aria-label="Assignment 2 at a glance: ' + ", ".join(f"{l} {v}" for v, l in cards) + '">\n'
            "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#fff}.g{fill:#c9a96a}.m{fill:#a8a8a8}"
            ".card{animation:up .8s ease-out both}.flow{stroke:#c9a96a;stroke-width:2;stroke-dasharray:6 8;fill:none;"
            "animation:run 1s linear infinite}.box{fill:#1d1d1d;stroke:#887149}.glow{animation:pulse 2.4s ease-in-out infinite}"
            "@keyframes up{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}"
            "@keyframes run{to{stroke-dashoffset:-28}}@keyframes pulse{0%,100%{opacity:.45}50%{opacity:1}}"
            "@media (prefers-reduced-motion:reduce){*{animation:none!important}}</style>\n"
            '<rect width="1000" height="300" rx="16" fill="#111"/>\n'
            '<text x="40" y="44" font-size="24" font-weight="bold">Assignment 2 at a glance</text>\n')
    boxes = ["characters", "embeddings", "block 1", "block 2", "block 3", "block 4", "next character"]
    body = ['<path class="flow" d="M60 115H940"/>']
    for i, b in enumerate(boxes):
        x = 40 + i * 134
        body.append(f'<rect class="box glow" style="animation-delay:{i * .3:.1f}s" x="{x}" y="90" width="116" height="50" rx="9"/>'
                    f'<text x="{x + 58}" y="120" font-size="14" text-anchor="middle">{b}</text>')
    for i, (v, l) in enumerate(cards):
        x = 40 + i * 233
        body.append(f'<g class="card" style="animation-delay:{.2 + i * .25:.2f}s"><rect class="box" x="{x}" y="190" width="218" height="82" rx="10"/>'
                    f'<text x="{x + 109}" y="230" font-size="30" font-weight="bold" text-anchor="middle" class="g">{v}</text>'
                    f'<text x="{x + 109}" y="256" font-size="13" text-anchor="middle">{l}</text></g>')
    assert abs(f["T256 bs8"] - .7016) < 1e-9
    (ROOT / "assets/glance.svg").write_text(head + "\n".join(body) + "\n</svg>\n")


def sweep(path, name):
    full = Image.open(path).convert("RGB")
    w = min(full.width, 1000)
    full = full.resize((w, round(full.height * w / full.width)), Image.LANCZOS)
    faded = Image.blend(full, Image.new("RGB", full.size, "white"), .8)
    frames = []
    for k in range(1, 31):
        edge = round(w * k / 30)
        f = faded.copy()
        f.paste(full.crop((0, 0, edge, full.height)), (0, 0))
        if k < 30:
            ImageDraw.Draw(f).rectangle([edge - 3, 0, edge, full.height], fill=(180, 145, 80))
        frames.append(f)
    gif(frames, ANIM / f"{name}.gif", 90, 1800)


def main(logo_banner=None):
    ANIM.mkdir(parents=True, exist_ok=True)
    chart("01_default_run", default_run)
    chart("02_full_runs", curves(["T128 bs32", "T256 bs16", "T256 bs8", "T384 bs8", "T512 bs8"],
                                 ["context 128, batch 32", "context 256, batch 16", "context 256, batch 8",
                                  "context 384, batch 8", "context 512, batch 8"], [INK, GREY, GOLD, BLUE, RED],
                                 "Full-budget runs: logged validation loss", ylim=(.65, 2.4)))
    keys = ["uniform", "unigram", "bigram"]
    chart("03_baselines", bars(keys + ["default GPT", "final GPT"],
                               [R["baselines"][k] for k in keys] + [R["default_loss"], R["final"]["T256 bs8"]],
                               "How far the model is from simple counting", [GREY] * 3 + [INK, GOLD], (0, 5.0), "{:.3f}"))
    order = sorted(R["final"], key=R["final"].get)
    chart("04_all_settings", bars(order, [R["final"][k] for k in order], "Every full-budget setting (one seed each)",
                                  [GOLD if k == "T256 bs8" else INK for k in order], (.6, .85), "{:.3f}", 35))
    chart("05_window_effect", window_chart)
    chart("06_rope", rope_chart)
    size = ["T256 bs8 d96", "T256 bs8", "T256 bs8 L6", "T256 bs8 d192"]
    chart("07_model_size", bars(["width 96\n481 K", "width 128\n838 K", "6 layers\n1.23 M", "width 192\n1.85 M"],
                                [R["final"][k] for k in size], "Same compute: a bigger model sees less text",
                                [INK, GOLD, INK, INK], (.6, .85)))
    chart("08_schedule", schedule)
    typing()
    sweep(ROOT / "submission/report/figures/fig_architecture.png", "architecture")
    if (FIG / "demo.png").exists():
        sweep(FIG / "demo.png", "demo")
    if logo_banner:
        banner(logo_banner)
    glance()
    print("figures written")


def default_run(ax, share):
    c = R["curves"]["default"]
    xs = np.array(c["step"])
    limit = share * xs[-1]
    for key, label, colour in [("val", "validation", GOLD), ("train", "training", INK)]:
        px = np.append(xs[xs <= limit], limit)
        py = np.append(np.array(c[key])[xs <= limit], np.interp(limit, xs, c[key]))
        ax.plot(px, py, color=colour, lw=2, label=label)
        ax.plot(px[-1], py[-1], "o", color=colour)
    ax.axhline(C["uniform_loss"], ls=":", color=GREY)
    ax.text(1500, C["uniform_loss"] - .2, "uniform guess ln 96", color=GREY, ha="center")
    ax.set_xlim(0, 3060)
    ax.set_ylim(.6, 4.8)
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (nats per character)")
    ax.set_title("Default model: 3,000 steps")
    ax.legend(loc="center right")


if __name__ == "__main__":
    import os

    main(os.environ.get("LOGO_BANNER", ROOT.parent / "Assignment1-MLP-Nonlinear-Classification/assets/banner.png"))
