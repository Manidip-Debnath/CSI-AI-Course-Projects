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
        page = browser.new_page(viewport={"width": 720, "height": 620})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((ROOT / "docs/demo.html").as_uri())
        page.add_style_tag(content="body{padding-bottom:600px}")

        def add(section, ms):
            page.evaluate("n => window.scrollTo(0, document.querySelectorAll('h2')[n].offsetTop - 12)", section)
            frames.append(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))
            times.append(ms)

        add(0, 1500)
        page.select_option("#heur", "z")
        add(0, 1500)
        page.select_option("#heur", "m")
        page.click("#floor", position={"x": 450, "y": 280})
        add(0, 1500)
        page.click("#new")
        add(1, 900)
        for _ in range(8):
            if page.is_disabled("#t1"):
                break
            page.click("#t1")
            add(1, 1400)
        for v in ("0.05", "0.1", "0.3", "0.5"):
            page.fill("#p", v)
            add(2, 1100)
        for eps in ("0.1", "0.3", "0.5"):
            page.fill("#eps", eps)
            page.click("#learn")
            add(3, 1600)
        times[-1] = 2500
        browser.close()
    assert not errors, errors
    palette = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "figures/anim/demo.gif"
    palette[0].save(out, save_all=True, append_images=palette[1:], duration=times, loop=0, optimize=True)
    print(len(frames), "frames", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
