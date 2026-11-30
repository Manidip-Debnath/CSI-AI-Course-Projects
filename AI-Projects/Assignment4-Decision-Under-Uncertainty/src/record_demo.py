"""figures/anim/demo.gif: a recording of docs/demo.html being used. Needs playwright and its Chromium."""
import io

from PIL import Image
from playwright.sync_api import sync_playwright

import submitted

ROOT = submitted.ROOT
SIZE = (720, 520)


def main():
    frames, times, errors = [], [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((ROOT / "docs/demo.html").as_uri())
        page.add_style_tag(content="body{padding-bottom:600px}")

        def add(section, ms):
            page.evaluate("n => window.scrollTo(0, document.querySelectorAll('h2')[n].offsetTop - 12)", section)
            frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            times.append(ms)

        def slide(section, name, values):
            for v in values:
                page.fill(f"#{name}", str(v))
                add(section, 260)
            times[-1] = 1500

        add(0, 1200)
        slide(0, "low", range(35, 86, 5))
        slide(0, "low", [30])
        slide(0, "q", [65, 75, 85, 90, 95])
        add(1, 1200)
        slide(1, "t", [40, 30, 20, 15, 10])
        add(2, 1200)
        slide(2, "w", [11000, 12000, 13000, 16000, 20000])
        times[-1] = 2600
        browser.close()
    assert not errors, errors
    palette = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "figures/anim/demo.gif"
    palette[0].save(out, save_all=True, append_images=palette[1:], duration=times, loop=0, optimize=True)
    print(len(frames), "frames", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
