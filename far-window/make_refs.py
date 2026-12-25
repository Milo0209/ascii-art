# /// script
# dependencies = ["numpy", "pillow"]
# ///
"""Paint the three reference pictures of Far Window and embed them in index.html.

uv run make_refs.py [--only light|peak|moon] [--preview DIR] [--no-embed]

Everything is computed: height fields from noise, seen through a small ray marcher, with sun, cast shadows,
haze and water. --preview writes the raster pictures plus what about 200x75 text cells keep of them.
"""
import argparse, base64, io, json, pathlib, re
import numpy as np
from PIL import Image, ImageDraw

W, H = 1600, 1000            # painted size
OUT = (1200, 750)            # embedded size
HERE = pathlib.Path(__file__).resolve().parent
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------- noise ----------
def table(seed): return np.random.default_rng(seed).random((256, 256), dtype=np.float32)
def noised(x, y, tab):
    """Value noise in -1..1 with its two derivatives."""
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - xi).astype(np.float32), (y - yi).astype(np.float32)
    u, v = fx**3 * (fx * (fx * 6 - 15) + 10), fy**3 * (fy * (fy * 6 - 15) + 10)
    du, dv = 30 * fx**2 * (fx * (fx - 2) + 1), 30 * fy**2 * (fy * (fy - 2) + 1)
    a, b = tab[yi & 255, xi & 255], tab[yi & 255, (xi + 1) & 255]
    c, d = tab[(yi + 1) & 255, xi & 255], tab[(yi + 1) & 255, (xi + 1) & 255]
    k = a - b - c + d
    return 2 * (a + (b - a) * u + (c - a) * v + k * u * v) - 1, 2 * du * (b - a + k * v), 2 * dv * (c - a + k * u)
def fbm(x, y, seed, octaves=6, gain=0.5, ridged=False):
    tab, s, amp, tot = table(seed), 0, 1.0, 0
    for _ in range(octaves):
        n = noised(x, y, tab)[0]
        s = s + amp * ((1 - 2 * np.abs(n)) if ridged else n); tot += amp; amp *= gain
        x, y = 1.6 * x - 1.2 * y + 17.3, 1.2 * x + 1.6 * y + 9.1
    return s / tot
def eroded(x, y, seed, octaves=11):
    """fbm whose small octaves fade on steep slopes: ridges stay sharp, valleys smooth, like eroded rock."""
    tab, s, b = table(seed), 0, 1.0; dx = dy = 0
    for _ in range(octaves):
        n, nx, ny = noised(x, y, tab)
        dx, dy = dx + nx * 0.55, dy + ny * 0.55
        s = s + b * n / (1 + dx * dx + dy * dy); b *= 0.5
        x, y = 1.6 * x - 1.2 * y, 1.2 * x + 1.6 * y
    return s

def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def mix(a, b, t):
    t = np.asarray(t, np.float32); t = t[..., None] if t.ndim == 2 else t
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t
def rgb(*c): return np.array(c, np.float32) / 255
def blur(a, r):
    """Gaussian blur of a float array with 0..1 values."""
    ch = [np.asarray(Image.fromarray(c.astype(np.float32), "F").resize((max(2, int(c.shape[1] / max(1, r / 2))), max(2, int(c.shape[0] / max(1, r / 2)))), Image.BOX)
          .resize((c.shape[1], c.shape[0]), Image.BICUBIC)) for c in (np.moveaxis(a, 2, 0) if a.ndim == 3 else [a])]
    return np.stack(ch, 2) if a.ndim == 3 else ch[0]
def bilinear(m, x, y):
    h, w = m.shape[:2]
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    xi, yi = x.astype(int), y.astype(int); fx, fy = x - xi, y - yi
    if m.ndim == 3: fx, fy = fx[..., None], fy[..., None]
    return (m[yi, xi] * (1 - fx) + m[yi, xi + 1] * fx) * (1 - fy) + (m[yi + 1, xi] * (1 - fx) + m[yi + 1, xi + 1] * fx) * fy

# ---------- height field seen in perspective ----------
class Land:
    """hmap[z, x] over world x0..x0+size, z0..z0+size; the camera sits at (0, cam, 0) and looks along +z."""
    def __init__(s, hmap, x0, z0, size): s.h, s.x0, s.z0, s.k, s.size = hmap.astype(np.float32), x0, z0, hmap.shape[0] / size, size
    def at(s, m, x, z): return bilinear(m, (x - s.x0) * s.k, (z - s.z0) * s.k)
    def normals(s):
        gz, gx = np.gradient(s.h); gx, gz = gx * s.k, gz * s.k
        l = np.sqrt(gx * gx + gz * gz + 1); return np.stack([-gx / l, 1 / l, -gz / l], 2)
    def shadow(s, sun, steps=150, soft=0.02):
        """1 in the light, 0 in cast shadow: march each map point towards the sun."""
        hm = s.h[::2, ::2]; n = hm.shape[0]; zz, xx = np.mgrid[0:n, 0:n].astype(np.float32); lit = np.ones_like(hm)
        hl = np.hypot(sun[0], sun[2]); ux, uz, uy = sun[0] / hl, sun[2] / hl, sun[1] / hl / s.k * 2
        d = 1.5
        for _ in range(steps):
            q = bilinear(hm, xx + ux * d, zz + uz * d) - (hm + uy * d)
            inside = (xx + ux * d >= 0) & (xx + ux * d < n) & (zz + uz * d >= 0) & (zz + uz * d < n)
            lit = np.minimum(lit, np.where(inside, 1 - np.clip(q / (soft * (1 + d * 0.02)), 0, 1), 1)); d *= 1.04
        return np.repeat(np.repeat(lit, 2, 0), 2, 1)
    def view(s, cam, horizon, f, near, far, steps=1500):
        """For every pixel: distance along z (inf = sky) and the world x there."""
        z = near * (far / near) ** (np.arange(steps) / (steps - 1))
        sx = (np.arange(W) - W / 2) / f
        ys = horizon - f * (s.at(s.h, z[:, None] * sx, np.repeat(z[:, None], W, 1)) - cam) / z[:, None]
        top = np.minimum.accumulate(ys, 0); D = np.full((H, W), np.inf, np.float32)
        for c in range(W):
            t = -top[:, c]; r = -np.arange(H, dtype=np.float32); j = np.searchsorted(t, r); ok = j < steps
            j1 = np.minimum(j, steps - 1); j0 = np.maximum(j1 - 1, 0)
            w = np.clip((r - t[j0]) / np.maximum(t[j1] - t[j0], 1e-6), 0, 1)
            D[:, c] = np.where(ok, z[j0] + (z[j1] - z[j0]) * w, np.inf)
        return D, np.where(np.isfinite(D), D, 0) * sx[None, :]

def unit(v): v = np.array(v, np.float32); return v / np.linalg.norm(v)
def finish(img, grain=0.012, seed=1):
    img = np.clip(img, 0, None); img = img / (1 + np.clip(img - 0.8, 0, None) * 0.6)      # soft shoulder
    img = img + np.random.default_rng(seed).normal(0, grain, img.shape[:2])[..., None]
    return np.clip(img, 0, 1)

# ---------- 1: lighthouse in a storm ----------
def light():
    hor = 560.0; f = 1500.0
    lamp = (1010.0, 158.0)
    # storm sky: noise folded by noise, on a plane that recedes to the horizon
    p = np.clip((hor - YY) / hor, 0.0, 1); depth = 1 / (p + 0.22)
    u, v = (XX - W / 2) / W * depth * 2.6, depth * 1.9
    qx, qy = fbm(u + 3, v, 11, 5), fbm(u, v + 7, 12, 5)
    c = fbm(u * 1.25 + 1.5 * qx, v * 1.25 + 1.5 * qy, 13, 8, 0.52)
    c2 = fbm(u * 1.25 + 1.5 * qx - 0.10, v * 1.25 + 1.5 * qy - 0.16, 13, 8, 0.52)
    rim = np.clip((c - c2) * 3.2, -0.5, 1)
    dens = smooth(-0.45, 0.5, c)
    gap = np.exp(-(((XX - 420) / 430) ** 2 + ((YY - 430) / 120) ** 2))           # a tear in the clouds
    sky = mix(rgb(112, 132, 150), rgb(20, 27, 40), dens) * (0.62 + 0.75 * rim)[..., None]
    sky += gap[..., None] * rgb(255, 214, 160) * (1.05 - dens * 0.85)[..., None] * 0.95
    sky *= (0.72 + 0.4 * smooth(0, hor, YY))[..., None]
    sky *= (1 - 0.45 * np.exp(-(((XX - 1080) / 300) ** 2 + ((YY - 330) / 210) ** 2)))[..., None]      # a dark bank behind the tower
    # sea and rock as one height field
    n = 2048; size = 60.0; zz, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n * size; xx -= size / 2; zz += 1
    wx = xx + 0.8 * fbm(xx * 0.25, zz * 0.25, 21, 4)
    sea = np.zeros_like(xx)
    for i, (kx, kz, a) in enumerate([(0.16, 1.0, 0.24), (-0.3, 1.75, 0.12), (0.55, 2.7, 0.06), (-1.0, 3.9, 0.035)]):
        ph = wx * kx + zz * kz + 1.6 * fbm(xx * 0.3, zz * 0.3, 30 + i, 3)
        sea += a * (2 * (1 - np.abs(np.sin(ph))) ** 1.3 - 0.7) * (0.55 + 0.9 * np.clip(0.5 + fbm(xx * 0.22 + i, zz * 0.16, 25, 3), 0, 1))                   # sharp crests, wide troughs
    sea += 0.10 * fbm(xx * 1.3, zz * 2.2, 41, 7, 0.55)
    rx, rz = 2.45, 17.5                                                          # the rock
    d = np.hypot((xx - rx) / 5.0, (zz - rz) / 3.6) + 0.20 * fbm(xx * 0.5, zz * 0.5, 51, 5)
    rock = 3.1 * np.clip(1 - d, -0.4, 1)
    rock = rock + (0.85 * fbm(xx * 0.8 + 5, zz * 0.8, 52, 9, 0.55, True) - 0.1) * smooth(1.15, 0.6, d)
    rock = np.where(d < 0.30, rock * 0.45 + 2.35 * 0.55, rock)
    for x0, z0, r0, h0 in [(-5.2, 13.5, 1.5, 1.0), (-7.6, 16, 1.9, 1.3), (8.6, 14.0, 1.6, 0.9)]:   # skerries
        e = np.hypot(xx - x0, (zz - z0) * 1.2) / r0
        rock = np.maximum(rock, h0 * (1 - e) + 0.8 * (fbm(xx * 1.1, zz * 1.1, 53, 8, 0.55, True)) * smooth(1.3, 0.5, e) - 0.15)
    land = Land(np.maximum(sea, rock), -size / 2, 1.0, size)
    D, X = land.view(1.75, hor, f, 2.2, 58)
    D = np.where(np.isinf(D) & (YY > hor), 57.9, D)                              # flat far sea up to the horizon
    Z = np.where(np.isfinite(D), D, 58); X = Z * (XX - W / 2) / f
    N = land.at(land.normals(), X, Z); sh = land.at(land.shadow(unit([-0.72, 0.44, -0.34])), X, Z)
    S, R = land.at(sea, X, Z), land.at(rock, X, Z); isrock = smooth(-0.03, 0.05, R - S)
    sun = unit([-0.72, 0.44, -0.34]); dif = np.clip(N @ sun, 0, 1) * sh
    # water: sky mirrored by the facing ratio, light coming through the crests, foam
    view = np.stack([-X, np.full_like(X, 1.75), -Z], 2); view /= np.linalg.norm(view, axis=2, keepdims=True)
    fres = 0.04 + 0.96 * (1 - np.clip((N * view).sum(2), 0, 1)) ** 4
    refl = np.clip(N[..., 2] * -1.5 + 0.5, 0, 1)
    glint = np.exp(-(((XX - 420) / 330) ** 2))
    water = mix(rgb(10, 26, 36), rgb(126, 150, 162), fres * (0.35 + 0.65 * (1 - refl)))
    water += (smooth(0.0, 0.45, S) * 0.40)[..., None] * rgb(60, 150, 140)
    water += (fres * glint * 0.75)[..., None] * rgb(255, 214, 160)
    fo = fbm(X * 2.4, Z * 1.3, 61, 8, 0.6, True); crest = smooth(0.20, 0.55, S + 0.34 * fo)
    near_rock = np.exp(-np.clip(S - R, 0, 9) * 1.5) * smooth(0.0, 0.5, 0.45 + fo * 0.9)
    lace = smooth(0.30, 0.75, fo) * smooth(-0.25, 0.2, S) * 0.55
    foam = np.clip(crest + near_rock + lace, 0, 1)
    water = mix(water, rgb(222, 232, 236) * (0.62 + 0.55 * dif)[..., None], foam * 0.94)
    tex = fbm(X * 4, Z * 4 + R * 5, 62, 6)
    stone = mix(rgb(38, 42, 52), rgb(232, 204, 170), dif ** 0.8) * (0.9 + 0.7 * tex)[..., None]
    stone *= (0.55 + 0.45 * smooth(0.1, 1.0, R))[..., None]                       # wet and dark near the water
    ground = mix(water, stone, isrock)
    haze = 1 - np.exp(-np.clip(Z - 8, 0, 99) * 0.028)
    ground = mix(ground, mix(rgb(92, 108, 122), rgb(236, 206, 166), glint * 0.75), haze)
    far = (D > 57.8) & np.isfinite(D); q = np.clip((YY - hor) / 46, 0, 1)            # beyond the map: a hazy strip with streaks
    strip = mix(rgb(70, 86, 100), rgb(226, 198, 160), glint * 0.8) * (0.80 + 0.45 * fbm(XX / 60, YY / 2.5, 63, 5) + 0.12 * q)[..., None]
    img = np.where(far[..., None], strip, np.where(np.isfinite(D)[..., None], ground, sky))
    # the tower: a tapered cylinder lit from the left
    x0, base, top = lamp[0], 470.0, 196.0
    t = (base - YY) / (base - top); half = 42 - 14 * np.clip(t, 0, 1); nx = (XX - x0) / half
    m = smooth(1.0, 0.94, np.abs(nx)) * (t < 1) * (YY < base + 14)
    shade = np.clip(0.36 + 0.80 * np.clip(-0.72 * nx + 0.45 * np.sqrt(np.clip(1 - nx * nx, 0, 1)), 0, 1), 0, 1.1)
    stripe = (np.floor(t * 5 + 0.0) % 2 == 1)
    col = np.where(stripe[..., None], rgb(232, 76, 56), rgb(244, 238, 226))
    img = mix(img, col * (shade * (0.92 + 0.16 * fbm(XX / 40, YY / 14, 71, 5)))[..., None], m)
    def box(xa, xb, ya, yb, c, side=True):
        nonlocal img
        k = smooth(xa - 1, xa + 1, XX) * smooth(xb + 1, xb - 1, XX) * smooth(ya - 1, ya + 1, YY) * smooth(yb + 1, yb - 1, YY)
        s = 1.15 - 0.9 * np.clip((XX - xa) / (xb - xa), 0, 1) if side else np.ones_like(XX)
        img = mix(img, rgb(*c) * s[..., None], k)
    box(x0 - 42, x0 + 42, 186, 197, (170, 174, 180)); box(x0 - 23, x0 + 23, 132, 186, (255, 236, 176), False)   # gallery, lantern
    for q in (-23, -8, 8, 23): box(x0 + q - 1.8, x0 + q + 1.8, 130, 186, (30, 32, 38), False)
    for q in range(-42, 43, 10): box(x0 + q - 1, x0 + q + 1, 168, 187, (60, 64, 72), False)
    box(x0 - 42, x0 + 42, 167, 170, (90, 94, 102))
    dome = ((XX - x0) / 31) ** 2 + ((YY - 133) / 28) ** 2; img = mix(img, rgb(190, 56, 44) * (1.0 - 0.6 * np.clip((XX - x0 + 26) / 52, 0, 1))[..., None], smooth(1.05, 0.95, dome) * (YY < 134))
    box(x0 - 2, x0 + 2, 84, 108, (60, 62, 70), False)
    for wy in (415, 335, 255): box(x0 - 14, x0 - 3, wy, wy + 19, (34, 30, 36), False)
    # keeper's house beside it
    box(x0 + 52, x0 + 140, 424, 478, (206, 200, 190)); roof = (YY > 396) & (YY < 426) & (np.abs(XX - x0 - 96) < 50 - (426 - YY) * 0.75)
    img = np.where(roof[..., None], rgb(96, 50, 44) * (0.75 + 0.4 * fbm(XX / 9, YY / 4, 72, 3))[..., None], img)
    for q in (68, 112): box(x0 + q, x0 + q + 13, 440, 455, (255, 206, 110), False)
    # breakers thrown up at the rock: plumes built from ragged noise
    rnd = np.random.default_rng(5)
    for px, py, w, h, a in [(690, 690, 190, 330, 1.0), (800, 726, 170, 170, 0.95), (1400, 680, 170, 250, 0.9), (1290, 716, 150, 130, 0.9), (960, 744, 200, 100, 0.95), (1130, 742, 200, 96, 0.95), (300, 690, 150, 190, 0.85), (90, 740, 150, 100, 0.8)]:
        q = (py + 26 - YY) / h; lean = (XX - px - 34 * np.clip(q, 0, 1.4) ** 1.4 * w / 100)
        nn = fbm(XX / 46 + px, YY / 60 + q * 0.6, 80, 8, 0.62); st = fbm(np.arctan2(lean, (q + 0.35) * h) * 9, q * 1.6, 81, 6, 0.6)
        body = 1.05 - np.abs(lean) / (w * (0.55 + 0.55 * np.clip(q, 0, 1))) - np.clip(q, 0, 2) * 0.92 + 0.62 * nn + 0.42 * st
        al = smooth(0.0, 0.75, body) * smooth(-0.12, 0.1, q) * a
        img = mix(img, mix(rgb(150, 168, 178), rgb(250, 250, 246), np.clip(0.55 + 0.7 * nn + 0.35 * st - lean / w * 0.3, 0, 1)), al * 0.96)
    for _ in range(700):                                                        # flying drops
        px, py = [(700, 560), (1410, 560), (790, 640)][rnd.integers(3)]; X0 = int(px + rnd.normal(20, 60)); Y0 = int(py - abs(rnd.normal(0, 110)))
        if 2 < X0 < W - 3 and 2 < Y0 < H - 3: img[Y0:Y0 + 2, X0:X0 + 2] = img[Y0:Y0 + 2, X0:X0 + 2] * 0.6 + 0.32
    g = np.exp(-np.hypot(XX - lamp[0], YY - lamp[1]) / 60); img = img + g[..., None] * rgb(255, 216, 140) * 0.85
    wat = np.isfinite(D) * (1 - isrock) * (YY > hor + 8)
    return finish(img), wat, dict(name="light", title="The Keeper's Light", poi=[0.62, 0.22], lamp=[lamp[0] / W, lamp[1] / H])

# ---------- 2: snow range at last light, mirrored in a lake ----------
def peak():
    shore = 610.0; f = 1350.0
    n = 2048; size = 40.0; zz, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n * size; xx -= size / 2; zz += 4
    e = eroded(xx * 0.17 + 5.3, zz * 0.17 + 2.2, 4, 9)
    r = fbm(xx * 0.2 + 1, zz * 0.2, 5, 5, 0.5, True)
    h = 1.6 + 2.3 * e + 0.9 * r
    for px, pz, w, up_, sd in [(1.7, 22, 3.4, 5.2, 60), (-7.2, 25, 3.0, 3.2, 61), (9.5, 26, 3.0, 2.6, 62)]:      # summits with ribs running down from them
        dx, dz = xx - px + 0.5 * fbm(xx * 0.6, zz * 0.6, sd, 4), zz - pz; q = np.hypot(dx, dz) / w; ang = np.arctan2(dz, dx)
        rib = fbm(np.cos(ang) * 2.6 + q * 0.35, np.sin(ang) * 2.6, sd + 5, 5, 0.55, True)
        h += up_ * np.exp(-q ** 1.05) * (0.86 + 0.28 * rib * smooth(0.0, 0.5, q))
    h = h * 0.90 + 0.30 * smooth(1.0, 3.5, h) * fbm(xx * 0.42, zz * 0.42, 66, 8, 0.45, True)
    h *= smooth(8.5, 21, zz + 1.3 * fbm(xx * 0.3, zz * 0.3, 6, 4)); h -= 0.06
    land = Land(h, -size / 2, 4.0, size); sun = unit([-0.88, 0.36, -0.22])
    cam = 0.10; D, X = land.view(cam, shore, f, 5, 43)
    Z = np.where(np.isfinite(D), D, 43); X = np.where(np.isfinite(D), X, 0)
    nm = land.normals(); N = land.at(nm, X, Z); Y = land.at(h, X, Z); lit = land.at(land.shadow(sun, soft=0.05), X, Z)
    ao = np.clip(0.75 + 0.55 * land.at(h - blur(h, 60), X, Z), 0.35, 1.25)
    bump = fbm(X * 5, Z * 5 + Y * 6, 7, 6, 0.6)
    dif = np.clip(N @ sun + 0.10 * bump, 0, 1) * lit
    snow = smooth(0.40, 0.52, N[..., 1] + 0.07 * bump + 0.03 * (Y - 2.6)) * smooth(0.5, 1.5, Y + 0.5 * bump)
    alb = mix(rgb(82, 74, 80) * (0.8 + 0.7 * bump)[..., None], rgb(244, 246, 255), snow)
    warm = mix(rgb(255, 150, 92), rgb(255, 206, 150), smooth(1.0, 5.0, Y))
    col = alb * (dif[..., None] * warm * 2.0 + ao[..., None] * rgb(74, 96, 164) * (0.45 + 0.55 * N[..., 1])[..., None])
    forest = smooth(0.62, 0.25, Y + 0.45 * fbm(X * 1.5, Z * 1.5, 8, 5)) ; col = mix(col, rgb(34, 46, 58) * (0.8 + 1.0 * np.clip(fbm(X * 12, Z * 5 + Y * 10, 9, 4), -0.5, 1))[..., None] + dif[..., None] * rgb(90, 60, 30) * 0.5, forest)
    haze = 1 - np.exp(-np.clip(Z - 11, 0, 99) * 0.026)
    col = mix(col, mix(rgb(196, 140, 148), rgb(120, 126, 176), smooth(0.4, 4, Y)), haze * smooth(6.5, 0.0, Y) ** 0.6)
    # sky: evening gradient with thin, combed clouds catching the last light
    p = np.clip(YY / shore, 0, 1)
    sky = mix(rgb(30, 44, 96), rgb(122, 112, 164), smooth(0, 0.6, p)); sky = mix(sky, rgb(255, 176, 132), smooth(0.35, 1.05, p))
    qx = fbm(XX / 420, YY / 200, 31, 5); c = fbm(XX / 360 + 1.1 * qx + YY / 700, YY / 88 + 0.9 * qx, 32, 8, 0.55)
    c2 = fbm(XX / 360 + 1.1 * qx + YY / 700, YY / 88 + 0.9 * qx + 0.2, 32, 8, 0.55)
    cl = smooth(0.0, 0.5, c + 0.10)
    sky = mix(sky, mix(rgb(96, 78, 122), rgb(255, 190, 150), np.clip(0.55 + 2.6 * (c2 - c) * -1, 0, 1)), cl * 0.8)
    up = np.where(np.isfinite(D)[..., None], col, sky)
    # firs along the far shore
    rnd = np.random.default_rng(3)
    def firs(img, trees):
        """Firs as drooping branch strokes, some with snow; list of (x, foot, height, haze)."""
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
        for cx, base, h, tone in trees:
            n = int(8 + h / 7); lw = max(1, int(h / 110)); dr.line([(cx, base), (cx, base - h)], fill=(14, 16, 24), width=max(1, int(h / 60)))
            for i in range(n * 2):
                q = (i / 2 + rnd.random()) / n; y = base - h * (1 - 0.94 * q); L = h * 0.23 * q ** 0.8 * rnd.uniform(0.6, 1.1)
                for sd in (-1, 1):
                    for k in range(1 + int(h > 200) * 8):
                        l = L * rnd.uniform(0.35, 1); ty = y + l * rnd.uniform(0.25, 0.55) + rnd.uniform(0, h / n); x1 = cx + sd * l
                        c = np.array((14, 22, 32)) * rnd.uniform(0.7, 1.7) + tone * np.array((60, 50, 80)); c = c + (np.array((120, 70, 40)) * 0.5 if sd < 0 and rnd.random() < 0.3 else 0)
                        dr.line([(cx, y), (cx + sd * l * 0.55, y + (ty - y) * 0.35), (x1, ty)], fill=tuple(int(v) for v in c), width=max(1, lw * 2 // 3))
                        if h > 100 and rnd.random() < 0.16: dr.line([(cx + sd * l * 0.45, y + (ty - y) * 0.28 - lw), (x1, ty - lw)], fill=tuple(int(v) for v in np.array((128, 126, 168)) * rnd.uniform(0.5, 1.1)), width=max(1, lw // 2))
        return np.asarray(im, np.float32) / 255
    trees = []
    for _ in range(420):
        cx = rnd.uniform(0, W); trees.append((cx, shore + 2, rnd.uniform(14, 34) * (0.7 + 0.9 * abs(cx - 860) / 800), 0.22))
    up = firs(up.astype(np.float32), trees)
    # the lake: the same picture upside down, shaken more and more towards the viewer
    d = np.clip((YY - shore) / (H - shore), 0, 1); persp = 1 / (d + 0.05)
    rip = fbm(XX / 160 * (0.5 + persp * 0.1), persp * 3.4, 41, 5, 0.55); rip2 = fbm(XX / 50 * (0.3 + persp * 0.1), persp * 11, 42, 4, 0.6)
    ys = shore - (YY - shore) * 1.08 + (rip * 26 + rip2 * 15) * d ** 0.7; xs = XX + rip2 * 9 * d
    mir = bilinear(up, xs, np.clip(ys, 0, shore - 1))
    mir = mir * mix(rgb(232, 224, 236), rgb(120, 140, 178), d ** 0.8) + (np.clip(rip2 + rip, 0, 1) * 0.10 * d)[..., None] * rgb(200, 190, 230)
    breeze = smooth(0.12, 0.4, fbm(XX / 700, persp * 1.1, 43, 4)) * smooth(0.0, 0.1, d) * smooth(0.6, 0.2, d); mir = mix(mir, rgb(186, 160, 184), breeze * 0.35)
    img = np.where((YY > shore)[..., None], mir, up); up = img
    up[int(shore) - 1:int(shore) + 2] *= 0.6
    # near shore: snowy stones and two big firs that frame the view
    up = firs(up, [(c, b, h, 0.0) for c, b, h in [(-20, 1010, 820), (225, 1000, 440), (95, 1010, 640), (1575, 1010, 560), (1470, 1000, 330)]])
    sn = 935 - 26 * fbm(XX / 210, XX * 0, 51, 5) - 70 * smooth(420, 0, XX) - 50 * smooth(1240, 1600, XX)
    st = smooth(-2, 2, YY - sn); tex = 0.6 * fbm(XX / 260 + YY / 90, YY / 34, 52, 7, 0.5)
    img = mix(up, mix(rgb(62, 74, 122), rgb(206, 196, 222), np.clip(0.42 + 1.1 * tex + 0.25 * smooth(30, 0, YY - sn), 0, 1)), st)
    wat = (YY > shore + 3) * (1 - st)
    return finish(img), wat, dict(name="peak", title="Last Light on the Range", poi=[0.555, 0.30], lamp=None)

# ---------- 3: canyon under a huge moon ----------
def moon():
    hor = 520.0; f = 1150.0; mx, my, mr = 1030.0, 300.0, 212.0
    n = 2048; size = 60.0; zz, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n * size; xx -= size / 2; zz += 1.5
    river = 0.5 + 2.4 * np.sin(zz * 0.21 + 0.4) + 0.9 * np.sin(zz * 0.47 + 1) - 0.4
    d = np.abs(xx - river) / (1.0 + 0.055 * zz) + 1.1 * fbm(xx * 0.32, zz * 0.32, 14, 6, 0.5) + 0.35 * fbm(xx * 1.3, zz * 1.3, 15, 5, 0.55, True)
    raw = np.clip((d - 0.75) * 0.72, 0, 3.4)
    mesa = smooth(0.12, 0.22, fbm(xx * 0.15 + 4, zz * 0.13, 16, 5)) * smooth(16, 24, zz); raw += mesa * 2.2
    steps = raw * 2.1; fl = np.floor(steps); q = steps - fl                       # hard layers make cliffs, soft ones slopes
    h = (fl + 0.30 * q + 0.70 * smooth(0.62, 0.92, q)) / 2.1 + 0.05 * fbm(xx * 2.2, zz * 2.2, 17, 7, 0.55)
    land = Land(h, -size / 2, 1.5, size); sun = unit([-0.72, 0.36, -0.60]); cam = 3.35
    D, X = land.view(cam, hor, f, 2.0, 60); Z = np.where(np.isfinite(D), D, 60); X = np.where(np.isfinite(D), X, 0)
    N = land.at(land.normals(), X, Z); Y = land.at(h, X, Z); lit = land.at(land.shadow(sun, soft=0.05), X, Z)
    ao = np.clip(0.8 + 0.5 * land.at(h - blur(h, 50), X, Z), 0.3, 1.2)
    crack = fbm(X * 3.2 + Z * 3.2, Y * 1.1, 18, 7, 0.6, True); grit = fbm(X * 6, Z * 6 + Y * 9, 19, 6, 0.6)
    band = fbm(Y * 7.5 + 0.35 * fbm(X * 0.5, Z * 0.5, 20, 3), Y * 0 + 3, 22, 4, 0.65)
    dif = np.clip(N @ sun * 1.05 + 0.13 * grit + 0.10 * crack, 0, 1) * lit
    alb = mix(rgb(150, 66, 44), rgb(236, 172, 116), np.clip(0.5 + 0.95 * band, 0, 1)) * (0.92 + 0.35 * grit)[..., None]
    scrub = smooth(0.62, 0.85, N[..., 1]) * smooth(0.1, 0.4, fbm(X * 3, Z * 3, 23, 5, 0.6)); alb = mix(alb, rgb(84, 82, 60), scrub * 0.6)
    col = alb * (dif[..., None] * rgb(255, 176, 112) * 1.75 + ao[..., None] * rgb(70, 72, 124) * 0.80)
    fresh = np.abs(X - (0.1 + 2.4 * np.sin(Z * 0.21 + 0.4) + 0.9 * np.sin(Z * 0.47 + 1))); wat = smooth(0.62, 0.50, fresh + 0.06 * grit) * (Y < 0.32) * np.isfinite(D)
    rip = fbm(X * 3, Z * 9, 24, 5); col = mix(col, rgb(168, 176, 220) * (0.75 + 0.5 * rip)[..., None], wat)
    haze = 1 - np.exp(-np.clip(Z - 7, 0, 99) * 0.030); col = mix(col, rgb(150, 112, 150), haze * 0.9)
    # sky and moon: grey seas from slow noise, craters as small lit bowls, brighter rays
    p = np.clip(YY / hor, 0, 1); sky = mix(rgb(16, 18, 54), rgb(76, 58, 118), smooth(0, 0.62, p)); sky = mix(sky, rgb(226, 138, 136), smooth(0.45, 1.05, p))
    rnd = np.random.default_rng(8)
    for _ in range(900):
        sx, sy, b = rnd.integers(2, W - 3), int(rnd.uniform(0, 1) ** 1.5 * 470), rnd.random() ** 5
        sky[sy:sy + 1 + (b > 0.3) + (b > 0.75), sx:sx + 1 + (b > 0.3) + (b > 0.75)] += (0.25 + 0.75 * b) * (1 - sy / 500)
    ux, uy = (XX - mx) / mr, (YY - my) / mr; r2 = ux * ux + uy * uy; uz = np.sqrt(np.clip(1 - r2, 0, 1)); sxu, syu = ux / (0.6 + 0.4 * uz), uy / (0.6 + 0.4 * uz)
    seas = smooth(-0.02, 0.30, fbm(sxu * 1.35 + 2.6 + 0.4 * fbm(sxu * 3, syu * 3, 25, 4), syu * 1.35 + 5.2, 26, 5, 0.45))
    alb = 0.98 - 0.50 * seas + 0.10 * fbm(sxu * 7, syu * 7, 27, 6, 0.6)
    for _ in range(110):
        a, rr = rnd.uniform(0, 6.283), np.sqrt(rnd.random()) * 0.97; cx, cy = rr * np.cos(a), rr * np.sin(a); cr = 0.010 + 0.055 * rnd.random() ** 5; fz = max(0.3, np.sqrt(1 - rr * rr))
        dx, dy = ux - cx, uy - cy; al = (dx * np.cos(a) + dy * np.sin(a)) / fz; ac = -dx * np.sin(a) + dy * np.cos(a); q = np.sqrt(al * al + ac * ac) / cr
        k = q < 1.5; alb[k] += (np.where(q < 1, -0.05 + 0.11 * (dx * 0.7 + dy * 0.7) / cr, 0.07 * (1.5 - q) * 2))[k]
    for cx, cy, s in [(-0.15, 0.66, 1.0), (-0.42, 0.05, 0.5)]:
        a = np.arctan2(uy - cy, ux - cx); q = np.hypot(ux - cx, uy - cy); alb += s * 0.26 * smooth(0.05, 0.6, fbm(a * 4, a * 0 + s * 9, 28, 4) + 0.12) * np.exp(-q * 2.4) + s * 0.25 * np.exp(-(q / 0.05) ** 2)
    disc = np.clip(alb, 0.1, 1.2)[..., None] * mix(rgb(255, 222, 188), rgb(255, 246, 226), smooth(0.7, -0.9, uy)) * (0.70 + 0.34 * uz)[..., None]
    cover = smooth(1.006, 0.994, np.sqrt(r2)); veil = smooth(0.35, 1.15, uy) * 0.42
    halo = np.exp(-np.clip(np.sqrt(r2) - 1, 0, 9) * 2.2) * 0.36
    sky = sky + halo[..., None] * rgb(255, 206, 190); sky = mix(sky, mix(disc, sky, veil), cover)
    qx = fbm(XX / 500, YY / 120, 33, 4); c = fbm(XX / 420 + qx, YY / 40 + 0.8 * qx, 34, 7, 0.55)
    sky = mix(sky, mix(rgb(120, 74, 122), rgb(255, 178, 150), np.clip(0.5 + c, 0, 1)), smooth(0.05, 0.5, c) * smooth(250, 420, YY) * 0.75)
    img = np.where(np.isfinite(D)[..., None], col, sky)
    return finish(img), wat, dict(name="moon", title="Moonrise over Red Canyon", poi=[mx / W, 0.36], lamp=None)

# ---------- output ----------
def save_preview(img, meta, out):
    im = Image.fromarray((img * 255).astype(np.uint8)).resize(OUT, Image.LANCZOS); im.save(out / f"{meta['name']}.png")
    g = np.asarray(im.convert("L").resize((200, 63), Image.BOX), np.float32); lo, hi = np.percentile(g, [1, 99])
    Image.fromarray((np.clip((g - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).resize((1200, 750), Image.NEAREST).save(out / f"{meta['name']}-cells.png")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); ap.add_argument("--preview"); ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args(); refs = []
    for fn in (light, peak, moon):
        if a.only and fn.__name__ != a.only: continue
        img, wat, meta = fn()
        if a.preview: save_preview(img, meta, pathlib.Path(a.preview))
        def uri(im, **kw): b = io.BytesIO(); im.save(b, "WEBP", method=6, **kw); return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()
        meta["src"] = uri(Image.fromarray((img * 255).astype(np.uint8)).resize(OUT, Image.LANCZOS), quality=80)
        meta["water"] = uri(Image.fromarray((np.clip(wat, 0, 1) * 255).astype(np.uint8)).resize((150, 94), Image.BOX), quality=60)
        refs.append(meta); print(meta["name"], len(meta["src"]) // 1024, "KB, water mask", len(meta["water"]) // 1024, "KB")
    if not a.no_embed and not a.only:
        total = sum(len(m["src"]) + len(m["water"]) for m in refs); assert total < 500_000, total
        page = HERE / "index.html"; js = ",\n".join(json.dumps(m) for m in refs)
        new, k = re.subn(r"(// <refs>[^\n]*\n).*?(\n// </refs>)", lambda m: f"{m[1]}const REFS = [\n{js}\n];{m[2]}", page.read_text(), flags=re.S)
        assert k == 1, "no <refs> markers"; page.write_text(new); print("embedded", total // 1024, "KB")
