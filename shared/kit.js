// Shared helpers for the ASCII pieces. Edit shared/kit.js, then run tools/sync_kit.py: it copies this
// text between the <kit> markers of every piece, so each piece stays one self-contained HTML file.

// Cell grid whose pitch is a whole number of device pixels, so one cell can be cleared without touching its
// neighbours. `g` is the text layer's context, already scaled by dpr, with font and textBaseline set.
// dx, dy push the glyph into its cell: some letters start a pixel or two left of or above their origin.
function fitGrid(g, W, H, dpr, lineH) {
  const adv = g.measureText('M').width * dpr, o = Math.ceil(adv), t = document.createElement('canvas'), q = t.getContext('2d');
  t.width = o * 3; t.height = o * 6;       // every printable character on one spot: its ink box, in device pixels
  q.setTransform(dpr, 0, 0, dpr, o, o); q.font = g.font; q.textBaseline = g.textBaseline;
  for (let c = 33; c < 127; c++) q.fillText(String.fromCharCode(c), 0, 0);
  const ink = q.getImageData(0, 0, t.width, t.height).data; let x0 = o, x1 = o, y0 = o, y1 = o;
  for (let y = 0, i = 3; y < t.height; y++) for (let x = 0; x < t.width; x++, i += 4) if (ink[i]) {
    if (x < x0) x0 = x; if (x >= x1) x1 = x + 1; if (y < y0) y0 = y; if (y >= y1) y1 = y + 1; }
  const dx = o - x0, dy = o - y0, pw = Math.max(Math.round(adv), x1 - x0), ph = Math.max(Math.round(lineH * dpr), y1 - y0);
  const cols = Math.floor(W * dpr / pw), rows = Math.floor(H * dpr / ph);
  return { cols, rows, cw: pw / dpr, chh: ph / dpr, dx: dx / dpr, dy: dy / dpr,
    ox: Math.round((W * dpr - cols * pw) / 2) / dpr, oy: Math.round((H * dpr - rows * ph) / 2) / dpr };
}

// Dirty-cell cache: remembers what each cell shows and repaints only cells whose glyph or colour changed.
// Make a new one whenever the text layer was resized (a resized canvas is blank, and so is a new cache).
function cellCache(G) {
  const n = G.cols * G.rows;
  return { ch: new Uint16Array(n).fill(32), key: new Int32Array(n), list: new Int32Array(n), painted: 0, ink: 0 };
}
const GLYPH = [], INK = [];
// buf: CH (char code), CR CG CB (0-255), CA (alpha). `paint` replaces fillText for glyphs a piece draws itself.
function drawCells(g, G, buf, cache, paint) {
  const { CH, CR, CG, CB, CA } = buf, { ch, key, list } = cache, { cols, cw, chh, ox, oy } = G, n = CH.length;
  let d = 0, ink = 0;
  for (let i = 0; i < n; i++) {
    let c = CH[i], k = 0; const a = CA[i];
    if (c === 32 || a < 0.04) c = 32;
    else {
      const r = CR[i] < 0 ? 0 : CR[i] > 255 ? 255 : CR[i], gg = CG[i] < 0 ? 0 : CG[i] > 255 ? 255 : CG[i], b = CB[i] < 0 ? 0 : CB[i] > 255 ? 255 : CB[i];
      k = ((r >> 3) << 13) | ((gg >> 3) << 8) | ((b >> 3) << 3) | Math.min(7, (a * 8) | 0); ink++;
    }
    if (c === ch[i] && k === key[i]) continue;
    list[d++] = ch[i] === 32 ? i : ~i;   // ~i: the cell shows something that has to be cleared first
    ch[i] = c; key[i] = k;
  }
  const all = d > ink * 0.8;             // almost everything changed: one big clear is cheaper
  if (all) g.clearRect(0, 0, g.canvas.width, g.canvas.height);
  let last = -1;
  for (let j = 0, m = all ? n : d; j < m; j++) {
    let i = all ? j : list[j];
    const dirty = i < 0; if (dirty) i = ~i;
    const x = ox + (i % cols) * cw, y = oy + ((i / cols) | 0) * chh, c = ch[i], k = key[i];
    if (dirty) g.clearRect(x, y, cw, chh);
    if (c === 32) continue;
    if (k !== last) { g.fillStyle = INK[k] || (INK[k] = `rgba(${(k >> 13) << 3},${((k >> 8) & 31) << 3},${((k >> 3) & 31) << 3},${((k & 7) + 1) / 8})`); last = k; }
    const s = GLYPH[c] || (GLYPH[c] = String.fromCharCode(c));
    if (paint) paint(g, s, x, y); else g.fillText(s, x + G.dx, y + G.dy);
  }
  cache.painted = all ? ink : d; cache.ink = ink;
}

// Looping keyframe track: loopTrack(period, [[time, value], ...]) returns f(t). Cubic with weighted
// harmonic-mean tangents (zero where the direction turns), so it never overshoots a key, and the last key
// runs into the first one without a jump in value or speed.
function loopTrack(period, keys) {
  const n = keys.length, T = keys.map(k => k[0]), V = keys.map(k => k[1]);
  const h = T.map((t, i) => (i + 1 < n ? T[i + 1] : T[0] + period) - t);
  const s = V.map((v, i) => (V[(i + 1) % n] - v) / h[i]);
  const m = s.map((r, i) => { const p = (i + n - 1) % n, l = s[p], a = 2 * h[i] + h[p], b = h[i] + 2 * h[p];
    return l * r > 0 ? (a + b) / (a / l + b / r) : 0; });
  return t => {
    t = T[0] + (((t - T[0]) % period) + period) % period;
    let i = n - 1; while (T[i] > t) i--;
    const j = (i + 1) % n, u = (t - T[i]) / h[i], u2 = u * u, u3 = u2 * u;
    return V[i] * (2 * u3 - 3 * u2 + 1) + V[j] * (3 * u2 - 2 * u3) + h[i] * (m[i] * (u3 - 2 * u2 + u) + m[j] * (u3 - u2));
  };
}

// Circular portal: the scene on screen is kept as a picture and a round hole with a bright glyph rim grows
// in it, showing whatever the piece draws from now on. Call open() before the first new frame, step() each
// frame, rim() while filling the cells and cover() last, on the finished frame.
function portal(seconds = 1.5) {
  const old = document.createElement('canvas');
  let t = 1, x = 0, y = 0, R = 0;
  const RIM = 5;                          // rim width in rows
  return {
    get on() { return t < 1; },
    open(cv, px, py) { old.width = cv.width; old.height = cv.height; old.getContext('2d').drawImage(cv, 0, 0); x = px; y = py; t = 0; R = 0; },
    close() { t = 1; },
    step(dt, W, H, G) {
      if (t >= 1) return;
      t = Math.min(1, t + dt / seconds);
      R = t * t * (3 - 2 * t) * (Math.hypot(Math.max(x, W - x), Math.max(y, H - y)) + RIM * G.chh);
    },
    // put(col, row, glyph, f): f is 1 at the edge of the hole and falls to 0 inside it
    rim(G, put) {
      if (t >= 1) return;
      const w = RIM * G.chh;
      for (let r = 0; r < G.rows; r++) for (let c = 0; c < G.cols; c++) {
        const f = 1 - (R - Math.hypot(G.ox + (c + 0.5) * G.cw - x, G.oy + (r + 0.5) * G.chh - y)) / w;
        if (f <= 0 || f > 1.3 || Math.random() > f * 1.2) continue;
        put(c, r, '.:-=+*%#@'[Math.min(8, (f * 9) | 0)], Math.min(1, f));
      }
    },
    cover(ctx, W, H, G) {
      if (t >= 1) return;
      ctx.save(); ctx.beginPath(); ctx.rect(0, 0, W, H);
      for (let r = 0; r < G.rows; r++) {  // the hole, row by row, in whole cells
        const dy = G.oy + (r + 0.5) * G.chh - y, half = R * R - dy * dy; if (half <= 0) continue;
        const s = Math.sqrt(half);
        const a = Math.max(0, Math.ceil((x - s - G.ox) / G.cw - 0.5)), b = Math.min(G.cols, Math.floor((x + s - G.ox) / G.cw + 0.5)); if (b <= a) continue;
        const x0 = a === 0 ? 0 : G.ox + a * G.cw, x1 = b === G.cols ? W : G.ox + b * G.cw;
        const y0 = r === 0 ? 0 : G.oy + r * G.chh, y1 = r === G.rows - 1 ? H : G.oy + (r + 1) * G.chh;
        ctx.rect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.clip('evenodd'); ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(old, 0, 0, W, H); ctx.restore();
    }
  };
}

// Way back to the gallery, only for visitors who came from there (their link ends in ?g)
if (new URLSearchParams(location.search).has('g')) {
  const back = document.createElement('a');
  back.href = '../'; back.textContent = '\u2190 all pieces';
  back.style.cssText = 'position:fixed;top:12px;right:14px;z-index:2;padding:9px 14px;border-radius:99px;font:600 13px ui-monospace,Menlo,Consolas,monospace;' +
    'color:#ffc46b;background:rgba(12,11,29,.72);border:1px solid rgba(255,138,76,.55);text-decoration:none';
  document.body.append(back);
}
