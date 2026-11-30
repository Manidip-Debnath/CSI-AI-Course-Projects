"""figures/anim/demo.gif: a recording of docs/demo.html being used. Needs playwright and its Chromium."""
import io

from PIL import Image
from playwright.sync_api import sync_playwright

import submitted

ROOT = submitted.ROOT


def main():
    frames, times, errors = [], [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 720, "height": 520})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((ROOT / "docs/demo.html").as_uri())
        page.add_style_tag(content="body{padding-bottom:600px}")

        def add(section, ms):
            page.evaluate("n => window.scrollTo(0, document.querySelectorAll('h2')[n].offsetTop - 12)", section)
            frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            times.append(ms)

        add(0, 900)
        page.click("#start")
        for i in range(14):
            if i == 6:
                page.click("#push")
            page.wait_for_timeout(120)
            add(0, 160)
        for alpha, base in (("0.5", "0"), ("0.5", "0.5"), ("10", "0")):
            page.fill("#alpha", alpha)
            page.fill("#base", base)
            page.click("#train")
            add(1, 1800)
        for v in ("0.5", "0.7", "0.9", "0.99"):
            page.fill("#pib", v)
            add(2, 900)
        times[-1] = 2500
        browser.close()
    assert not errors, errors
    palette = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "figures/anim/demo.gif"
    palette[0].save(out, save_all=True, append_images=palette[1:], duration=times, loop=0, optimize=True)
    print(len(frames), "frames", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
