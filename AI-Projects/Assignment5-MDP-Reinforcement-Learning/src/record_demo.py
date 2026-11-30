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

        add(0, 1200)
        for v in (0.08, 0.06, 0.05, 0.045, 0.02, 0, 0.1):
            page.fill("#slip", str(v))
            add(0, 600)
        page.click("#walk")
        for _ in range(9):
            page.wait_for_timeout(250)
            add(0, 250)
        add(1, 800)
        page.click("#train")
        add(1, 2200)
        add(2, 800)
        page.click("#roll")
        add(2, 1800)
        page.check("#shared")
        page.click("#roll")
        add(2, 3000)
        browser.close()
    assert not errors, errors
    palette = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "figures/anim/demo.gif"
    palette[0].save(out, save_all=True, append_images=palette[1:], duration=times, loop=0, optimize=True)
    print(len(frames), "frames", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
