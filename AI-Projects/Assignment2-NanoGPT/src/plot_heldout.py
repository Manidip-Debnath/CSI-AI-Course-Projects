"""Charts of the held-out test and the learning replay (results/heldout/)."""
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
scores = json.loads((ROOT / "results/heldout/scores.json").read_text())
replay = json.loads((ROOT / "results/heldout/replay.json").read_text())
BLACK, GOLD = "#111111", "#887149"

fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
for ax, key, title in zip(axes, ("window_128", "own_window"), ("Both scored on 128 characters", "Each scored on its own window")):
    for x, name, colour in ((0, "baseline", BLACK), (1, "final", GOLD)):
        values = [r[key] for r in scores["runs"][name].values()]
        ax.scatter([x - 0.08, x, x + 0.08], values, color=colour)
        mean = scores["summary"][key][name]["mean"]
        ax.hlines(mean, x - 0.2, x + 0.2, color=colour)
        ax.annotate(f"{mean:.4f}", (x, mean), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks([0, 1], ["baseline", "final"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("held-out loss (lower is better)")
axes[0].set_ylim(0.69, 0.785)
fig.suptitle("Unused text, 3 seeds each: the gain appears only with the longer window", fontsize=11)
fig.tight_layout()
fig.savefig(ROOT / "figures/09_heldout.png", dpi=150)

mono = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), 17)
bold = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), 19)
frames = []
for s in replay["samples"]:
    frame = Image.new("RGB", (820, 330), "white")
    draw = ImageDraw.Draw(frame)
    draw.text((20, 14), f"Training step {s['step']:,}", font=bold, fill=GOLD)
    lines = [w for part in s["text"].split("\n") for w in (textwrap.wrap(part, 75) or [""])]
    for i, line in enumerate(lines[:11]):
        draw.text((20, 52 + 24 * i), line, font=mono, fill=BLACK)
    frames.append(frame)
frames[0].save(ROOT / "figures/anim/learning_replay.gif", save_all=True, append_images=frames[1:],
               duration=[1600] * (len(frames) - 1) + [4500], loop=0)
