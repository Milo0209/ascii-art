# ASCII Art

Live scenes drawn only in text characters. Every piece runs in the browser and reacts to you.

**[Open the gallery](https://milo0209.github.io/ascii-art/)**

<!-- <pieces> written by tools/build_gallery.py from pieces.json -->
### [Copper Ghost](https://milo0209.github.io/ascii-art/copper-ghost/?g)

A face routed as a circuit board: the traces draw themselves, light runs through the copper and the eyes follow you. Click for a surge. On a keyboard, press N to route the face again.

<p><a href="https://milo0209.github.io/ascii-art/copper-ghost/?g">
<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: light)" srcset="previews/copper-ghost-dawn-still.webp">
  <source media="(prefers-reduced-motion: reduce)" srcset="previews/copper-ghost-night-still.webp">
  <source media="(prefers-color-scheme: light)" srcset="previews/copper-ghost-dawn.webp">
  <img src="previews/copper-ghost-night.webp" alt="A calm face drawn as copper traces on a circuit board, with light pulses running through it">
</picture>
</a></p>

### [Far Window](https://milo0209.github.io/ascii-art/far-window/?g)

Pictures seen through text: a lighthouse in a storm, a snow range and a moon over a canyon, each opening through a round portal. Click for the next picture, or drop in your own. It stays on your device.

<p><a href="https://milo0209.github.io/ascii-art/far-window/?g">
<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: light)" srcset="previews/far-window-dawn-still.webp">
  <source media="(prefers-reduced-motion: reduce)" srcset="previews/far-window-night-still.webp">
  <source media="(prefers-color-scheme: light)" srcset="previews/far-window-dawn.webp">
  <img src="previews/far-window-night.webp" alt="A lighthouse in a storm, drawn in thousands of coloured letters, with its beam sweeping over the sea">
</picture>
</a></p>

### [Ember Hollow](https://milo0209.github.io/ascii-art/ember-hollow/?g)

A winter night at a campfire, simulated live: fire, wind, smoke, snow and fog, all of it letters. Move the pointer to steer the wind. Click to stoke the fire.

<p><a href="https://milo0209.github.io/ascii-art/ember-hollow/?g">
<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: light)" srcset="previews/ember-hollow-dawn-still.webp">
  <source media="(prefers-reduced-motion: reduce)" srcset="previews/ember-hollow-night-still.webp">
  <source media="(prefers-color-scheme: light)" srcset="previews/ember-hollow-dawn.webp">
  <img src="previews/ember-hollow-night.webp" alt="A campfire in a snowy clearing with pine trees, a cabin and a moon, drawn in text characters">
</picture>
</a></p>

<!-- </pieces> -->

## How it works

- Each piece is one self-contained HTML file: plain canvas and JavaScript, no libraries, no build step, no tracking.
- The screen is a grid of coloured character cells. Only cells that changed are drawn again, which keeps it smooth.
- Night and dawn follow your system theme, and calm motion follows your reduced-motion setting.
- The shared parts (grid, cell cache, looping keyframes, round portal) live in [`shared/kit.js`](shared/kit.js) and are copied into every piece.

## Add a piece

You need [uv](https://docs.astral.sh/uv/) and Google Chrome.

1. Copy an existing piece as the start and run `python3 tools/sync_kit.py`. The tools rely on what every piece has: the `// <kit>` markers, `?capture` with `window.__frame`, `?theme=night|dawn`, and the globals `cv`, `ctx`, `txt`, `tx`, `G`, `cells`, `cache`, `W`, `H`.
2. Add it at the top of `pieces.json` with all five fields: `folder`, `title`, `line`, `try` and `alt`.
3. Run `uv run tools/build_gallery.py` for the previews, the gallery page and this list, then `uv run tools/test_kit.py`.
