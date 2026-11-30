"""Looping GIFs: banner and training from the course data, figure sweeps from the saved figures.

Needs train.csv in data/ (or set A1_DATA). Run after make_figures.py.
"""
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

import mlp
import style
from style import plt

ROOT = mlp.ROOT
OUT = ROOT / "figures/anim"
GOLD, BLUE = (201, 169, 106), (90, 150, 220)


def save(frames, path, durations):
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True)


def banner(x, y, n=60):
    """Real training points turn behind the title; the logos stay as they are."""
    base = Image.open(ROOT / "assets/banner.png").convert("RGB").resize((1200, 450), Image.LANCZOS)
    top = 286
    band = np.asarray(base.crop((0, top, 1200, 450)))
    text = Image.fromarray((np.clip((band.max(2).astype(float) - 20) / 120, 0, 1) * 255).astype(np.uint8))
    halo = text.point(lambda v: 255 if v > 40 else 0).filter(ImageFilter.MaxFilter(11))
    pick = np.random.default_rng(0).choice(len(x), 700, replace=False)
    pts = (x[pick] - x.mean(0)) / np.abs(x - x.mean(0)).max()
    frames = []
    for k in range(n):
        a = 2 * np.pi * k / n
        rot = pts @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        layer = Image.new("RGB", (1200, 164), (11, 11, 11))
        d = ImageDraw.Draw(layer)
        for (px, py), label in zip(rot, y[pick]):
            cx, cy = 600 + px * 560, 82 - py * 76
            colour = GOLD if label == 1 else BLUE
            d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=tuple(int(c * .7) for c in colour))
        layer.paste((11, 11, 11), (0, 0), halo)
        layer.paste(base.crop((0, top, 1200, 450)), (0, 0), text)
        f = base.copy()
        f.paste(layer, (0, top))
        d = ImageDraw.Draw(f)
        start = int(k / n * 1500) - 300
        d.rectangle([0, top - 4, 1200, top - 1], fill=(136, 113, 73))
        d.rectangle([max(start, 0), top - 4, max(min(start + 300, 1200), 0), top - 1], fill=(240, 215, 150))
        frames.append(f)
    save(frames, ROOT / "assets/banner.gif", 100)


def training(x, y):
    """A fresh run of the submitted 64-64 architecture on an 80/20 split of the data."""
    from sklearn.model_selection import train_test_split

    torch.manual_seed(0)
    xtr, xva, ytr, yva = train_test_split(x, y, test_size=.2, random_state=0, stratify=y)
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
    a = torch.as_tensor(((xtr - mu) / sd).astype(np.float32))
    b = torch.as_tensor(((xva - mu) / sd).astype(np.float32))
    t = torch.as_tensor(ytr.astype(np.float32))
    net = mlp.MLP()
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    lo, hi = x.min(0) - .5, x.max(0) + .5
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 220), np.linspace(lo[1], hi[1], 180))
    grid = ((np.c_[gx.ravel(), gy.ravel()] - mu) / sd).astype(np.float32)
    shots = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 31, 38, 46, 56, 70, 90, 115, 150, 200, 260, 340, 450, 600, 800]
    frames, step, order = [], 0, []
    while True:
        if step in shots:
            p = mlp.proba(net, grid).reshape(gx.shape)
            acc = ((mlp.proba(net, b.numpy()) > .5) == yva).mean()
            fig, ax = plt.subplots(figsize=(7, 4.8), dpi=110)
            ax.contourf(gx, gy, p, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=.75)
            ax.scatter(x[:, 0], x[:, 1], c=y, s=4, cmap="RdBu_r", edgecolors="black", linewidths=.15)
            ax.set_title(f"64-64 network learning the data: step {step}, held-out accuracy {100 * acc:.1f}%", fontsize=10)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
            plt.close(fig)
        if step == shots[-1]:
            break
        if not order:
            order = list(torch.randperm(len(a)).split(64))
        i = order.pop()
        net.train()
        opt.zero_grad()
        loss_fn(net(a[i]), t[i]).backward()
        opt.step()
        step += 1
    save(frames, OUT / "training_64.gif", [220] * (len(frames) - 1) + [2200])


def sweep(path, name, n=30):
    """Loop a saved figure: faded, then restored left to right behind a gold line."""
    img = Image.open(path).convert("RGBA")
    full = Image.new("RGB", img.size, "white")
    full.paste(img, (0, 0), img)
    w = min(full.width, 1000)
    full = full.resize((w, round(full.height * w / full.width)), Image.LANCZOS)
    faded = Image.blend(full, Image.new("RGB", full.size, "white"), .8)
    frames = []
    for k in range(1, n + 1):
        edge = round(w * k / n)
        f = faded.copy()
        f.paste(full.crop((0, 0, edge, full.height)), (0, 0))
        if k < n:
            ImageDraw.Draw(f).rectangle([edge - 3, 0, edge, full.height], fill=(180, 145, 80))
        frames.append(f)
    save(frames, OUT / f"{name}.gif", [90] * (n - 1) + [1800])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x, y, _ = mlp.load()
    banner(x, y)
    training(x, y)
    for path in sorted((ROOT / "figures").glob("[01]*.png")):
        sweep(path, path.stem)
    sweep(ROOT / "assets/pipeline.png", "pipeline")
    sweep(ROOT / "figures/demo_playground.png", "demo_playground")
    print("animations written")


if __name__ == "__main__":
    main()
