"""figures/anim/demo.gif: a recording of docs/demo.html being used. Needs playwright and its Chromium."""
import io
import random

from PIL import Image
from playwright.sync_api import sync_playwright

import submitted

ROOT = submitted.ROOT
SIZE = (720, 640)


def shot(page, top):
    """One frame: the part of the page starting at the heading `top`."""
    page.evaluate("t => window.scrollTo(0, document.querySelectorAll('h2')[t].offsetTop - 12)", top)
    return Image.open(io.BytesIO(page.screenshot())).convert("RGB")


def main():
    random.seed(2)
    frames, times = [], []

    def add(image, ms):
        frames.append(image)
        times.append(ms)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": SIZE[0], "height": SIZE[1]})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.add_init_script("let s=7;Math.random=()=>(s=(s*48271)%2147483647)/2147483647;")
        page.goto((ROOT / "docs/demo.html").as_uri())
        page.add_style_tag(content="body{padding-bottom:700px}")
        for priority in ("0", "1"):  # uniform-cost, then A*
            page.select_option("#alg", priority)
            for _ in range(24):
                add(shot(page, 0), 200)
                if page.inner_text("#route").startswith("Route"):
                    break
                page.wait_for_timeout(220)
            add(shot(page, 0), 1800)
        page.select_option("#who", "both")
        page.wait_for_timeout(300)
        add(shot(page, 1), 900)
        for _ in range(5):  # play a best reply each turn, using the page's own exact values
            move = page.evaluate("""() => { if (over(board)) return -1; const v = value(board);
                return moves(board).find(i => -value(play(board, i)) === v); }""")
            if move < 0:
                break
            page.click(f"#board button:nth-child({move + 1})")
            add(shot(page, 1), 700)
            page.wait_for_function("() => !busy")
            add(shot(page, 1), 900)
        times[-1] = 2600
        result = page.inner_text("#status")
        browser.close()
    assert not errors, errors
    palette = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=64, dither=Image.Dither.NONE) for f in frames]
    out = ROOT / "figures/anim/demo.gif"
    palette[0].save(out, save_all=True, append_images=palette[1:], duration=times, loop=0, optimize=True)
    print(len(frames), "frames", out.stat().st_size, "bytes;", result)


if __name__ == "__main__":
    main()
