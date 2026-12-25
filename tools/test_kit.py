# /// script
# dependencies = ["playwright"]
# ///
"""Check shared/kit.js and every piece that uses it: uv run tools/test_kit.py

loopTrack stays between its keys and closes without a jump; in each piece the dirty-cell cache shows exactly
the pixels a full redraw would; no console errors. Prints how many cells were repainted.
"""
import pathlib, sys
from playwright.sync_api import sync_playwright

root = pathlib.Path(__file__).resolve().parent.parent
bad = []
def check(ok, what):
    print("ok  " if ok else "FAIL", what)
    if not ok: bad.append(what)

TRACK = """() => {
  const keys = [[0.3, 1], [0.5, 4], [2, 4.2], [2.1, -3], [5, 0], [5.2, 0.9]], P = 7, f = loopTrack(P, keys), e = 1e-6;
  let over = 0, jump = 0, kink = 0;
  keys.forEach(([a, v], i) => { const [b, w] = i + 1 < keys.length ? keys[i + 1] : [keys[0][0] + P, keys[0][1]];
    over = Math.max(over, Math.abs(f(a) - v));
    for (let k = 0; k <= 200; k++) { const y = f(a + (b - a) * k / 200); over = Math.max(over, Math.min(v, w) - y, y - Math.max(v, w)); }
    jump = Math.max(jump, Math.abs(f(a - e) - f(a + e)));
    kink = Math.max(kink, Math.abs((f(a) - f(a - e)) - (f(a + e) - f(a))) / e); });
  return [over, jump, kink, Math.abs(f(1) - f(1 + 3 * P)), Math.abs(f(-1) - f(P - 1))];
}"""
# step the page, then compare its cached text layer with the same cells drawn on an empty canvas
DIFF = """n => {
  const T0 = window.__T || performance.now(); window.__T = T0; let share = 0;
  for (let i = 0; i < n; i++) { window.__T += 1000 / 60; window.__frame(window.__T); share += cache.painted / Math.max(1, cache.ink); }
  const c = document.createElement('canvas'); c.width = txt.width; c.height = txt.height;
  const g = c.getContext('2d'); g.setTransform(tx.getTransform()); g.font = tx.font; g.textBaseline = tx.textBaseline; g.textAlign = tx.textAlign;
  drawCells(g, G, cells, cellCache(G), typeof paintGlyph === 'function' ? paintGlyph : undefined);
  const a = tx.getImageData(0, 0, c.width, c.height).data, b = g.getImageData(0, 0, c.width, c.height).data;
  let off = 0, worst = 0; for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); if (d > 2) off++; if (d > worst) worst = d; }
  return { off, worst, share: share / n, ink: cache.ink };
}"""

with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome")
    for page_path in sorted(root.glob("*/index.html")):
        name = page_path.parent.name
        for theme in ("night", "dawn"):
            page = br.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=2)
            errs = []; page.on("pageerror", lambda e: errs.append(str(e))); page.on("console", lambda m: m.type == "error" and errs.append(m.text))
            page.goto(f"{page_path.as_uri()}?capture&theme={theme}")
            page.wait_for_function("typeof window.__frame === 'function'")
            if theme == "night":
                over, jump, kink, wrap, neg = page.evaluate(TRACK)
                check(over < 1e-9 and jump < 1e-2 and kink < 1e-2 and wrap < 1e-9 and neg < 1e-9, f"{name}: loopTrack in range, seam closed ({over:.1e} {jump:.1e} {kink:.1e})")
            r = page.evaluate(DIFF, 240)
            check(r["off"] == 0, f"{name} {theme}: cache equals full redraw (off {r['off']}, worst {r['worst']}); repainted {r['share']:.0%} of {r['ink']} glyphs per frame")
            check(not errs, f"{name} {theme}: no console errors {errs[:2]}")
            page.close()
    br.close()
sys.exit(bool(bad))
