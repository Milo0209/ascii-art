# /// script
# dependencies = ["playwright", "pillow"]
# ///
"""Record a seamless looping GIF or animated WebP (by file ending) of an ASCII piece (its page must support ?capture).

uv run tools/record_banner.py ember-hollow night out.gif [--w 990 --h 420 --fps 20 --loop 6 --fade 1.2]

The page is stepped frame by frame (no real-time clock), so the result is smooth at any machine speed.
The last `fade` seconds are cross-faded into the first frames, so the GIF loops without a jump.
"""
import argparse, pathlib, subprocess, tempfile
from playwright.sync_api import sync_playwright
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("piece"); ap.add_argument("theme", choices=["night", "dawn"]); ap.add_argument("out")
ap.add_argument("--w", type=int, default=990); ap.add_argument("--h", type=int, default=420)
ap.add_argument("--fps", type=int, default=15); ap.add_argument("--loop", type=float, default=5.0)
ap.add_argument("--quality", type=int, default=55)
ap.add_argument("--fade", type=float, default=1.2); ap.add_argument("--colors", type=int, default=128); ap.add_argument("--warmup", type=float, default=6.0)
a = ap.parse_args()

page_path = pathlib.Path(__file__).resolve().parent.parent / a.piece / "index.html"
L, F, step_ms = round(a.loop * a.fps), round(a.fade * a.fps), 1000 / a.fps

with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
    tmp = pathlib.Path(tmp)
    browser = p.chromium.launch(channel="chrome")  # the installed Chrome, no download
    page = browser.new_page(viewport={"width": a.w, "height": a.h}, device_scale_factor=1)
    page.goto(f"{page_path.as_uri()}?capture&theme={a.theme}")
    page.wait_for_function("typeof window.__frame === 'function'")
    page.evaluate("""([ms, n]) => { window.__T = performance.now();
        window.__step = k => { for (let i = 0; i < k; i++) { window.__T += ms; window.__frame(window.__T); } };
        window.__step(n); }""", [step_ms, round(a.warmup * a.fps)])
    raw = []
    for i in range(L + F):
        page.evaluate("window.__step(1)")
        f = tmp / f"raw{i:04d}.png"; page.screenshot(path=str(f)); raw.append(f)
    browser.close()

    for i in range(L):
        img = Image.open(raw[i]).convert("RGB")
        if i < F:  # blend the continuation (L+i) into the start (i): frame L-1 -> frame 0 is continuous
            img = Image.blend(Image.open(raw[L + i]).convert("RGB"), img, i / F)
        img.save(tmp / f"out{i:04d}.png")

    if a.out.endswith(".webp"):
        frames = [Image.open(tmp / f"out{i:04d}.png") for i in range(L)]
        frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=round(step_ms), loop=0, quality=a.quality, method=4)
    else:
        pal = tmp / "pal.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps), "-i", str(tmp / "out%04d.png"),
                        "-vf", f"palettegen=max_colors={a.colors}:stats_mode=diff", str(pal)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(a.fps), "-i", str(tmp / "out%04d.png"), "-i", str(pal),
                        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", a.out], check=True)
print(a.out, pathlib.Path(a.out).stat().st_size // 1024, "KB")
