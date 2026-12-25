# /// script
# dependencies = ["numpy", "pillow"]
# ///
"""Model the face of Copper Ghost (an invented person) and bake it into index.html.

uv run copper-ghost/make_portrait.py            bakes the maps into index.html
uv run copper-ghost/make_portrait.py <folder>   only writes a preview, portrait.png

A height field (skull, sockets, nose, cheeks, lips, chin) is lit from the upper left, then eyes, brows, lips
and hair are painted on. Three maps go into the page: light, flow direction (0..pi) and region.
Face units: x = 0 is the middle of the face, y = 0 the eye line, the cheekbones are at x = +-1.
"""
import base64, pathlib, re, sys
import numpy as np
from PIL import Image

X0, X1, Y0, Y1 = -1.95, 1.95, -2.05, 2.75
MW, MH, SS = 156, 192, 5                 # baked size, supersampling
x, y = np.meshgrid(np.linspace(X0, X1, MW * SS), np.linspace(Y0, Y1, MH * SS))
px = (X1 - X0) / (MW * SS)


def blur(a, s):                          # gaussian, s in face units
    s /= px; r = int(s * 3) + 1; k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax in (0, 1):
        p = [(0, 0), (0, 0)]; p[ax] = (r, r)
        a = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), ax, np.pad(a, p, mode="edge"))
    return a


def bump(cx, cy, sx, sy, p=2): return np.exp(-(np.abs((x - cx) / sx) ** p + np.abs((y - cy) / sy) ** p) / 2)
def sm(a, b, v): t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def smooth_curve(v, pts):                # Catmull-Rom through the points
    P = np.array(pts, float); t = np.linspace(P[0, 0], P[-1, 0], 400); m = np.gradient(P[:, 1], P[:, 0])
    i = np.clip(np.searchsorted(P[:, 0], t, "right") - 1, 0, len(P) - 2); h = P[i + 1, 0] - P[i, 0]; u = (t - P[i, 0]) / h
    f = P[i, 1] * (2*u**3 - 3*u**2 + 1) + P[i + 1, 1] * (3*u**2 - 2*u**3) + h * (m[i] * (u**3 - 2*u**2 + u) + m[i + 1] * (u**3 - u**2))
    return np.interp(v, t, f)
def noise(a, b, seed):                   # value noise
    r = np.random.default_rng(seed).random((256, 256)); ai, bi = np.floor(a).astype(int), np.floor(b).astype(int)
    u, v = a - ai, b - bi; u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v); q = lambda i, j: r[(ai + i) % 256, (bi + j) % 256]
    return (q(0, 0) * (1 - u) + q(1, 0) * u) * (1 - v) + (q(0, 1) * (1 - u) + q(1, 1) * u) * v


ax = np.abs(x)
BAKE = len(sys.argv) < 2
# ---------- height field ----------
jaw = smooth_curve(y, [(-1.75, .30), (-1.5, .72), (-1.1, .97), (-.5, 1.06), (0, 1.05), (.45, 1.0), (.85, .88), (1.15, .70), (1.38, .47), (1.52, .27), (1.58, .02), (1.7, .001)])
face = sm(0, .03, jaw - ax) * (y < 1.58) * (y > -1.75)
z = 1.0 * np.sqrt(np.clip(1 - (ax / np.maximum(jaw, .02)) ** 2.5, 0, 1)) * np.sqrt(np.clip(1 - (np.abs(y + .05) / 1.72) ** 3.2, 0, 1))
z += .07 * bump(0, -.36, .62, .13)                                   # brow ridge
z -= .115 * (bump(-.42, -.02, .22, .17) + bump(.42, -.02, .22, .17))  # sockets
z += .06 * (bump(-.42, .0, .17, .10) + bump(.42, .0, .17, .10))     # eyeballs
z += .10 * (bump(-.60, .40, .24, .20) + bump(.60, .40, .24, .20))    # cheekbones
z -= .05 * (bump(-.62, .86, .17, .22) + bump(.62, .86, .17, .22))    # hollow below them
t = np.clip((y + .30) / .92, 0, 1)
z += (.07 + .27 * t ** 1.5) * np.exp(-(ax / (.075 + .055 * t)) ** 2 / 2) * sm(-.45, -.1, y) * (1 - sm(.60, .74, y))
z += .11 * bump(0, .57, .12, .10)                                    # nose tip
z += .10 * (bump(-.17, .61, .065, .07) + bump(.17, .61, .065, .07))  # nostril wings
z += .09 * bump(0, 1.0, .34, .22)                                    # mouth mound
z -= .035 * bump(0, .82, .045, .08)                                  # philtrum
z += .055 * bump(0, .935, .22, .045) + .075 * bump(0, 1.075, .19, .055)
z -= .045 * bump(0, 1.21, .22, .05)                                   # dip under the lower lip
z += .11 * bump(0, 1.38, .20, .13)                                   # chin


def light(z, amb=.20):
    zs = blur(z, .012); gy, gx = np.gradient(zs, px); n = np.sqrt(gx ** 2 + gy ** 2 + 1)
    L = np.array([-.50, -.52, .69]); L /= np.linalg.norm(L)
    lam = np.clip((-gx * L[0] - gy * L[1] + L[2]) / n, 0, 1)
    sh = np.ones_like(z)                 # march towards the light: soft self-shadow
    for d in np.arange(.03, 1.1, .03):
        s = int(d / px * abs(L[0]) / np.hypot(L[0], L[1])), int(d / px * abs(L[1]) / np.hypot(L[0], L[1]))
        up = np.pad(zs, ((s[1], 0), (s[0], 0)), mode="edge")[:z.shape[0], :z.shape[1]]
        sh = np.minimum(sh, 1 - np.clip((up - zs - d * L[2] / np.hypot(L[0], L[1])) / (.08 + .34 * d), 0, 1))
    ao = np.clip(1 - 1.5 * np.clip(blur(zs, .10) - zs, 0, 1) / .10 * .35, .45, 1)
    fill = np.clip((-gx * .75 - gy * -.1 + .55) / n, 0, 1)            # soft light from the right keeps the far cheek alive
    sh = .48 + .52 * blur(sh, .035)
    return amb * ao + .72 * lam * sh * ao + .24 * fill * ao + .16 * np.clip(-gy, 0, 1) / n   # and a little bounce from below


lum = light(z)
flow_z = blur(z, .06)

# ---------- neck, shoulders ----------
nx = x - .02
neckw = smooth_curve(y, [(.9, .56), (1.5, .53), (1.9, .56), (2.15, .74), (2.35, 1.15), (2.6, 1.62), (2.8, 1.8)])
nz = .55 * np.sqrt(np.clip(1 - (np.abs(nx) / neckw) ** 2.2, 0, 1)) + .022 * bump(-.2, 2.0, .06, .35) + .022 * bump(.24, 2.0, .06, .35)
nl = light(nz) * (.38 + .62 * sm(1.62, 2.12, y - .22 * (x < 0) * ax + .28 * nx.clip(0)))   # shadow of the jaw
neck = sm(0, .03, neckw - np.abs(nx)) * (y > .9)
cloth_y = 2.18 + .42 * np.exp(-(nx / .34) ** 2)                      # neckline of a dark top
cloth = sm(0, .03, y - cloth_y) * neck
nl = nl * (1 - cloth) + cloth * (.10 + .22 * light(nz) * (.6 + .4 * np.sin((y - .2 * ax) * 42)))
img = np.zeros_like(x); reg = np.zeros_like(x, int)
img = img * (1 - neck) + nl * neck; reg[neck > .5] = 1; reg[cloth > .5] = 4
img = img * (1 - face) + lum * face; reg[face > .5] = 1

# ---------- painted features ----------
feat = np.zeros_like(x); lips = np.zeros_like(x); f_ang = np.zeros_like(x)   # dark lines and lips are traced along their own line
def ink(mask, value, a=1.): global img; img = img * (1 - mask * a) + value * mask * a
def line(mask, yc):
    global feat, f_ang; on = mask > .45; feat = np.where(on, 1, feat); f_ang = np.where(on, np.arctan(np.gradient(yc, axis=1) / px), f_ang)

ink(bump(0, .70, .17, .055), .40, .75)                               # light under the nose, or it is one black hole
for s in (-1, 1):
    ex, u = .43 * s, (x - .43 * s) / .285 * s                        # u: -1 inner corner, 1 outer corner
    lid = -.135 * np.clip(1 - np.abs(u) ** 2.1, 0, 1) ** .75 - .022 * u
    low = .085 * np.clip(1 - np.abs(u) ** 2.4, 0, 1) - .022 * u
    ins = np.abs(u) < 1
    eye = sm(0, .015, y - lid) * sm(0, .015, low - y) * ins
    ink(eye, .80 - .30 * sm(.3, 1, np.abs(u)) - .25 * np.exp(-((y - lid) / .035) ** 2))
    r = np.hypot(x - ex, y + .022) + BAKE * 9                         # the page draws the iris itself
    ink(sm(.128, .112, r) * eye, .16 + .28 * sm(-.03, .08, y)); ink(sm(.060, .046, r) * eye, .02)
    ink(sm(.030, .016, np.hypot(x - ex + .035, y + .06)) * eye, 1.0)
    lash = np.exp(-((y - lid + .022) / .034) ** 2) * sm(1.14, .95, np.abs(u - .05)); ink(lash, .02, .97); line(lash, lid)
    ink(np.exp(-((y - lid + .115) / .017) ** 2) * sm(1.05, .7, np.abs(u - .05)), .30, .30)           # lid crease
    ink(np.exp(-((y - low - .012) / .014) ** 2) * sm(1.05, .8, np.abs(u - .1)), .20, .5)
    v = (x * s - .16) / .60                                          # brow: 0 inner end, 1 tail
    by = -.300 - .115 * np.sin(np.clip(v, 0, 1) ** .85 * 2.15) + .035 * np.clip(v, 0, 1)
    bh = (.066 * (1 - .62 * np.clip(v, 0, 1) ** 1.6)) * sm(-.05, .12, v) * sm(1.04, .8, v)
    brow = sm(1.25, .6, np.abs(y - by) / np.maximum(bh, 1e-4)) * (bh > .003); ink(brow, .05, .95); line(brow, by)
    ink(bump(.115 * s, .690, .050, .026), .04, .95)                  # nostrils

mv = x / .37
mid = 1.005 + .020 * np.cos(mv * 3.1) * (np.abs(mv) < 1) - .012 * mv ** 2
top = mid - (.112 * (1 - np.abs(mv) ** 1.7).clip(0) + .016 * bump(-.075, 1, .05, 9) + .016 * bump(.075, 1, .05, 9)) * (np.abs(mv) < 1)
bot = mid + .145 * (1 - np.abs(mv) ** 2.2).clip(0)
inm = np.abs(mv) < 1
ink(sm(0, .02, y - top) * sm(0, .01, mid - y) * inm, img * .50)
ink(sm(0, .01, y - mid) * sm(0, .02, bot - y) * inm, img * .80 + .14 * bump(-.08, 1.07, .10, .025))
lips = (sm(0, .02, y - top) * sm(0, .02, bot - y) * inm) > .5
slit = np.exp(-((y - mid) / .030) ** 2) * sm(1.08, .9, np.abs(mv)); ink(slit, .02, .97); line(slit, mid)
ink(bump(-.40, 1.0, .03, .03) + bump(.40, 1.0, .03, .03), .1, .5)

# ---------- hair: strands run round the head from a side part ----------
part = -.36
hx, hy = x - .0, y + .15
phi = np.arctan2(x - part * sm(.3, -1.5, y), -(y + .15))             # 0 at the part, + to the right, - to the left
rr = np.hypot(hx, hy)
inner = np.where(phi > 0,
    smooth_curve(phi, [(0, 1.12), (.35, 1.03), (.75, .97), (1.15, .97), (1.55, 1.00), (2.0, 1.04), (2.5, 1.22), (3.2, 1.6)]),
    smooth_curve(-phi, [(0, 1.12), (.35, 1.02), (.75, .99), (1.15, .99), (1.55, .99), (2.0, 1.04), (2.5, 1.22), (3.2, 1.6)]))
outer = smooth_curve(np.abs(phi), [(0, 1.70), (.4, 1.70), (.9, 1.56), (1.4, 1.46), (1.9, 1.60), (2.25, 1.98), (2.6, 2.4), (3.2, 2.9)])
outer = outer + .03 * np.sin(phi * 5 + 1) + .05 * (phi > 0) * sm(.8, 1.6, phi)
u = (rr - inner) / (outer - inner)
endy = 1.72 + .16 * noise(x * 9 + 40, x * 0, 5) + .10 * ax            # the tips
hair = sm(0, .05, u) * sm(1, .96, u) * sm(0, .06, endy - y)
hair *= 1 - sm(0, .05, .60 - ax) * (y > 1.0)
strand = .55 * noise(u * 13 + 7, phi * 1.3 + 20, 1) + .30 * noise(u * 31 + 3, phi * 2.2 + 20, 2) + .15 * noise(u * 60, phi * 3 + 20, 3)
sheen = np.exp(-((phi + .75) / .34) ** 2) * .85 + np.exp(-((phi - .62) / .28) ** 2) * .55 + np.exp(-((phi + 1.95) / .3) ** 2) * .35 + np.exp(-((phi - 1.95) / .28) ** 2) * .30
sheen *= np.exp(-((u - .55) / .36) ** 2)
hl = .045 + .16 * strand ** 1.5 + sheen * (.10 + .95 * np.clip(strand - .28, 0, 1) * 1.5)
hl += .26 * np.exp(-((u - .97) / .055) ** 2) * (.5 + .5 * strand)     # rim light keeps the outline readable
hl *= 1 - .8 * np.exp(-(phi / .035) ** 2) * (y < -.9)
shade = blur(hair, .07)                                              # hair throws a soft shadow on the skin
skin = (reg == 1) & (y < 1.7)
img = np.where(skin, img * (1 - .28 * shade), img)
img = img * (1 - hair) + hl * hair; reg[hair > .5] = 2

img = np.clip(img, 0, 1)
fade = sm(2.72, 2.35, y + .18 * np.maximum(0, ax - .8))               # the bust runs out into the board
img = np.clip(img + .55 * (img - blur(img, .11)) * (reg != 2), 0, 1)   # local contrast: cells are coarse
img *= fade; reg[(fade < .15)] = 0

# ---------- flow: along the hair, else along the contours of the form ----------
def angle(f): gy, gx = np.gradient(f); return np.arctan2(gx, -gy), np.hypot(gx, gy)
a_skin, _ = angle(flow_z); a_neck, _ = angle(blur(nz, .06)); a_hair, _ = angle(np.where(np.abs(u) < 3, u, 3))
ang = np.where(reg == 2, a_hair, np.where((face > .5), a_skin, a_neck))
c, s = blur(np.cos(2 * ang), .035), blur(np.sin(2 * ang), .035)       # double angle: direction without sign
ang = (np.arctan2(s, c) / 2) % np.pi
show = (feat > 0) & (reg == 1); reg[lips & (reg == 1)] = 6; reg[show] = 5
ang = np.where(reg >= 5, np.where(show, f_ang, 0) % np.pi, ang)

box = lambda a: a.reshape(MH, SS, MW, SS).mean((1, 3))
Lm = np.round(box(img) * 255).astype(np.uint8)
cc, ss = box(np.cos(2 * ang)), box(np.sin(2 * ang))
Am = (np.round(((np.arctan2(ss, cc) / 2) % np.pi) / np.pi * 256).astype(int) % 256).astype(np.uint8)
Rm = reg[SS // 2::SS, SS // 2::SS].astype(np.uint8)        # 1 skin, 2 hair, 4 cloth, 5 dark line, 6 lips

if len(sys.argv) > 1:
    out = pathlib.Path(sys.argv[1]); g = lambda a: Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    big = g(img); small = Image.fromarray(Lm).resize((84, 52), Image.BOX).resize((MW * SS, MH * SS), Image.NEAREST)
    fl = g((np.cos(2 * ang) + 1) / 2 * (reg > 0))
    sheet = Image.new("L", (MW * SS * 3, MH * SS)); [sheet.paste(im, (i * MW * SS, 0)) for i, im in enumerate((big, small, fl))]
    sheet.save(out / "portrait.png")

page = pathlib.Path(__file__).with_name("index.html")
if BAKE and page.exists():
    b = lambda a: base64.b64encode(a.tobytes()).decode()
    line = f"const MAP = {{ w: {MW}, h: {MH}, x0: {X0}, x1: {X1}, y0: {Y0}, y1: {Y1}, light: '{b(Lm)}', flow: '{b(Am)}', region: '{b(Rm)}' }};"
    new, n = re.subn(r"(// <portrait>[^\n]*\n).*?(\n// </portrait>)", lambda m: m[1] + line + m[2], page.read_text(), flags=re.S)
    page.write_text(new); print("baked" if n else "no <portrait> markers", len(line) // 1024, "KB")
