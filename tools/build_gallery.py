# /// script
# dependencies = ["playwright", "pillow"]
# ///
"""Rebuild the gallery from pieces.json (newest piece first): uv run tools/build_gallery.py [folder ...]

Records the missing previews (name a folder to record it again), then writes the cards in index.html, the
table in README.md and the reel of the newest pieces, which the GitHub profile shows.
"""
import html, json, pathlib, re, subprocess, sys
from PIL import Image, ImageSequence

root = pathlib.Path(__file__).resolve().parent.parent
shots = root / "previews"
pieces = json.loads((root / "pieces.json").read_text())
SITE, CODE = "https://milo0209.github.io/ascii-art", "https://github.com/Milo0209/ascii-art/tree/main"
FPS, REEL, FADE = 12, 4, 6               # frames per second, pieces in the reel, frames of cross-fade between them

again = [a.rstrip("/") for a in sys.argv[1:]]
for p in pieces:
    for theme in ("night", "dawn"):
        out = shots / f"{p['folder']}-{theme}.webp"
        if out.exists() and p["folder"] not in again:
            continue
        subprocess.run(["uv", "run", "-q", str(root / "tools/record_banner.py"), p["folder"], theme, str(out),
                        "--fps", str(FPS), "--loop", "4", "--fade", "1", "--quality", "45"], check=True)
        Image.open(out).convert("RGB").save(shots / f"{p['folder']}-{theme}-still.webp", quality=70)

def picture(name, alt, base="previews", attrs=""):
    return (f'<picture>\n'
            f'  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: light)" srcset="{base}/{name}-dawn-still.webp">\n'
            f'  <source media="(prefers-reduced-motion: reduce)" srcset="{base}/{name}-night-still.webp">\n'
            f'  <source media="(prefers-color-scheme: light)" srcset="{base}/{name}-dawn.webp">\n'
            f'  <img src="{base}/{name}-night.webp" {attrs}alt="{html.escape(alt)}">\n</picture>')

def fill(path, text):
    old = path.read_text()
    done, n = re.subn(r"(<!-- <pieces>[^\n]*\n).*?(<!-- </pieces> -->)", lambda m: m[1] + text + "\n" + m[2], old, flags=re.S)
    assert n == 1, f"{path.name}: markers missing"
    path.write_text(done)

fill(root / "index.html", "\n".join(
    f'<article>\n<div class="shot">{picture(p["folder"], p["alt"], attrs=("" if i < 1 else "loading=lazy ") + "width=990 height=420 ")}</div>\n'
    f'<div class="body"><h2><a href="{p["folder"]}/?g">{html.escape(p["title"])}</a></h2>\n<p>{html.escape(p["line"])}</p>\n'
    f'<p class="try">{html.escape(p["try"])}</p>\n<a class="code" href="{CODE}/{p["folder"]}" aria-label="Code of {html.escape(p["title"])}">code</a></div>\n</article>'
    for i, p in enumerate(pieces)))
fill(root / "README.md", "\n".join(
    f'### [{p["title"]}]({SITE}/{p["folder"]}/?g)\n\n{p["line"]} {p["try"]}\n\n'
    f'<p><a href="{SITE}/{p["folder"]}/?g">\n{picture(p["folder"], p["alt"])}\n</a></p>\n' for p in pieces))

for theme in ("night", "dawn"):
    clips = [[f.convert("RGB") for f in ImageSequence.Iterator(Image.open(shots / f"{p['folder']}-{theme}.webp"))] for p in pieces[:REEL]]
    out = []
    for i, clip in enumerate(clips):
        before = clips[i - 1][-FADE:]
        out += [Image.blend(before[k], f, (k + 1) / (FADE + 1)) if k < FADE else f for k, f in enumerate(clip[:-FADE])]
    out[FADE].save(shots / f"reel-{theme}-still.webp", quality=70)
    out[0].save(shots / f"reel-{theme}.webp", save_all=True, append_images=out[1:], duration=round(1000 / FPS), loop=0, quality=30, method=4)
Image.open(shots / "reel-night-still.webp").save(shots / "og.png")
for f in sorted(shots.iterdir()):
    print(f"{f.stat().st_size // 1024:6} KB  {f.name}")
