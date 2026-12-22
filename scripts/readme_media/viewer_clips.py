"""Animations of the champions for the READMEs, drawn by the repository's own viewer (viewers/).

Each animation is a set of panels; each panel is one body drawn by viewers/lihd/assets/js/lihd-viewer.js
(the WebGL viewer of the interactive page) from its data pack in viewers/lihd/data/ (built from the dense
CPU replays of the champions by viewers/build_packs.py). The script serves viewers/ on a local port, opens
it in headless Chromium with software WebGL, steps the viewer's clock frame by frame, screenshots every
panel, lays the panels out with their labels and encodes a GIF into docs/media/.

    python scripts/readme_media/viewer_clips.py [--only NAME ...] [--keep-frames DIR]

Animations (NAME: what it shows):
  hero_champions    the champion with the highest fitness of the main runs in each dimension (2D seed 7,
                    3D seed 42, 4D seed 7, 5D seed 42), 2 x 2, each in its dimension colour, camera following
                    the body, floor marks every 1 m and posts every 5 m; real time
  ralker_4D_views   the 4D ralker (main run, seed 7) as on the viewer's "4D ralker" tab: one large view along
                    x, z and w (up), coloured by the hidden y, posts every 5 m, and three small views that each leave out one
                    axis, coloured by the axis they leave out; real time
  all_champions     all 32 champions (rows 2D to 5D; columns: main seeds 42, 7, 123, 2026, 2718, then the
                    rolling-penalised seeds 42, 7, 123), each walking in place (camera following); real time
  viewer_tabs       the interactive page itself: its landing page and its 4D ralker and 5D ralker tabs, as
                    a visitor sees them (screenshots while the page plays)

Needs: Playwright for Python with its Chromium (pip install playwright; python -m playwright install
chromium), Pillow, numpy and ffmpeg. Runs on a CPU in a few minutes; no simulation is run.
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import io
import socketserver
import sys
import threading
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DIM_COLOURS, INK, MEDIA, PAPER, ROOT, encode_gif  # noqa: E402

VIEWERS = ROOT / "viewers"
FONT_DIR = ROOT / "analysis" / "common" / "fonts"
GREY = "#6b6b66"

# The capture page: the viewer script and its style sheet, plus larger marker labels so that they stay
# legible when GitHub shows the animation at phone width.
PAGE = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="lihd/assets/css/lihd.css">
<style>html, body { margin: 0; background: %s; overflow: hidden; }
 #host { position: absolute; left: 0; top: 0; }
 #host > div { position: absolute; }
 .lihd-mlabel { font: 600 %dpx sans-serif !important; letter-spacing: 0 !important; }
 .lihd-plabel { display: none !important; }</style>
<script src="lihd/assets/js/lihd-viewer.js"></script></head><body><div id="host"></div></body></html>"""

# Builds one viewer in #host. spec = {w, h, pack, view, panels: [{x, y, w, h, view}], main: {x, y, w, h}}
MAKE = """async (spec) => {
  const host = document.getElementById('host');
  host.innerHTML = ''; host.style.width = spec.w + 'px'; host.style.height = spec.h + 'px';
  const place = (r) => { const d = document.createElement('div');
    d.style.cssText = 'left:' + r.x + 'px;top:' + r.y + 'px;width:' + r.w + 'px;height:' + r.h + 'px';
    host.appendChild(d); return d; };
  const main = place(spec.main);
  const panels = (spec.panels || []).map(p => ({ el: place(p), view: p.view }));
  if (window.V) { window.V.destroy(); }
  window.V = LIHD.createViewer(main, { pack: spec.pack, view: spec.view, controls: 'none', autoplay: false,
      adaptive: false, hint: false, preserve: true, host: host, panels: panels.length ? panels : null });
  await window.V.ready; window.V.pause();
  return window.V.duration; }"""

SEEK = """async (t) => { window.V.seek(t);
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r)))); }"""


def font(size, bold=True):
    name = "lmroman10-bold.ttf" if bold else "lmroman10-regular.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), size)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def label(draw, xy, text, fnt, fill, pad=5):
    """Text on a chip of the page colour, so that it stays readable over the floor and its marks."""
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=fnt)
    draw.rounded_rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], radius=4, fill=PAPER)
    draw.text(xy, text, font=fnt, fill=fill)


def ramp_legend(draw, x, y, w, h, colours, left, right, fnt):
    """The viewer's colour ramp as a bar, with a word at each end."""
    draw.text((x, y), left, font=fnt, fill=INK)
    x += draw.textlength(left, font=fnt) + 8
    rgb = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in colours]
    for k in range(w):
        t = k / (w - 1) * (len(rgb) - 1)
        i = min(len(rgb) - 2, int(t))
        f = t - i
        col = tuple(int(round(rgb[i][j] * (1 - f) + rgb[i + 1][j] * f)) for j in range(3))
        draw.line([(x + k, y + 6), (x + k, y + 6 + h)], fill=col)
    draw.text((x + w + 8, y), right, font=fnt, fill=INK)


def serve(folder: Path):
    handler = functools.partial(QuietHandler, directory=str(folder))
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class Capture:
    """One headless Chromium page that serves viewers/ and draws bodies with the viewer."""

    def __init__(self, label_px=22):
        self.label_px = label_px

    async def __aenter__(self):
        from playwright.async_api import async_playwright
        self.server = serve(VIEWERS)
        self.base = "http://127.0.0.1:%d/" % self.server.server_address[1]
        self.pw = await async_playwright().start()
        self.browser = await self.pw.chromium.launch(
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        self.page = await self.browser.new_page(viewport={"width": 1400, "height": 1000})
        html = PAGE % (PAPER, self.label_px)
        await self.page.route(self.base + "__capture.html",
                              lambda route: route.fulfill(body=html, content_type="text/html"))
        await self.page.goto(self.base + "__capture.html")
        await self.page.wait_for_function("!!window.LIHD")
        return self

    async def __aexit__(self, *exc):
        await self.browser.close()
        await self.pw.stop()
        self.server.shutdown()

    async def frames(self, spec, times):
        """Draw spec at each time (seconds) and return the screenshots (PIL images of spec's size)."""
        await self.page.evaluate(MAKE, spec)
        out = []
        for t in times:
            await self.page.evaluate(SEEK, t)
            png = await self.page.screenshot(clip=dict(x=0, y=0, width=spec["w"], height=spec["h"]))
            out.append(Image.open(io.BytesIO(png)).convert("RGB"))
        return out


def body_view(dim, **extra):
    """The default view of a body of dimension dim: x across, the last axis up, a third axis in depth."""
    axes = {2: [0, -1, 1], 3: [0, 1, 2], 4: [0, 2, 3], 5: [0, 3, 4]}[dim]
    view = dict(axes=axes, colour=dict(by="plain"), surface="solid", follow=True,
                camera=dict(az=0, el=4, dist=4.2) if dim == 2 else dict(az=20, el=22, dist=4.4))
    view.update(extra)
    return view


def save_frames(frames, keep, name):
    """With --keep-frames, also save the frames of an animation as PNG files (to re-encode or inspect them)."""
    if keep:
        folder = Path(keep) / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            f.save(folder / ("%04d.png" % i))


def times_between(t0, t1, fps):
    n = int(round((t1 - t0) * fps))
    return [t0 + i / fps for i in range(n)]


def crossfade_loop(frames, n):
    """Blend the last n frames into the first n so that the loop does not jump; returns len(frames) - n frames."""
    if n <= 0:
        return frames
    body = frames[n:-n] if len(frames) > 2 * n else frames
    tail = []
    for i in range(n):
        a = (i + 1) / (n + 1)
        tail.append(Image.blend(frames[len(frames) - n + i], frames[i], a))
    return frames[n:len(frames) - n] + tail if len(frames) > 2 * n else body


# ---------------------------------------------------------------------------------------------- hero

HERO = [  # (dimension, pack, label): the main-run champion with the highest fitness of each dimension
    (2, "lihd/data/2d_s7.json", "2D"),
    (3, "lihd/data/3d_s42.json", "3D"),
    (4, "lihd/data/4d_ralker_s7.json", "4D"),
    (5, "lihd/data/5d_ralker_s42.json", "5D"),
]


async def hero_champions(cap, keep):
    W, H = 440, 275            # one panel; the animation is 2 x 2 panels, 880 x 550
    fps, t0, t1, fade = 12, 2.5, 7.5, 3
    times = times_between(t0, t1, fps)
    tiles = []
    for dim, pack, name in HERO:
        spec = dict(w=W, h=H, main=dict(x=0, y=0, w=W, h=H), pack=pack,
                    view=body_view(dim, markers=dict(style="posts", every=5, minor=1)))
        tiles.append(await cap.frames(spec, times))
        print("  drew", name, flush=True)
    f_lab = font(34)
    out = []
    for k in range(len(times)):
        im = Image.new("RGB", (2 * W, 2 * H), PAPER)
        for i, (dim, _, name) in enumerate(HERO):
            x, y = (i % 2) * W, (i // 2) * H
            im.paste(tiles[i][k], (x, y))
            label_chip = (x + 12, y + H - 46)      # bottom left, clear of the distance labels
            label(ImageDraw.Draw(im), label_chip, name, f_lab, DIM_COLOURS[dim])
        d = ImageDraw.Draw(im)
        d.line([(W, 0), (W, 2 * H)], fill=PAPER, width=4)
        d.line([(0, H), (2 * W, H)], fill=PAPER, width=4)
        out.append(im)
    out = crossfade_loop(out, fade)
    save_frames(out, keep, "hero_champions")
    return encode_gif(out, MEDIA / "hero_champions.gif", fps=fps, colours=96, dither="none")


# ------------------------------------------------------------------------------------ 4D ralker views

async def ralker_4D_views(cap, keep):
    W, HM, HS = 880, 370, 220     # width, main view height, small view height
    ws = W // 3
    fps, t0, t1, fade = 12, 2.0, 6.5, 3
    view = dict(axes=[0, 2, 3], colour=dict(by="drop"), surface="solid", follow=True,
                turn=dict(plane=[1, 2], angle=0), camera=dict(az=20, el=20, dist=3.6),
                markers=dict(style="posts", every=5, minor=1))
    small_cam = dict(az=28, el=16, dist=3.4)      # a little farther than the main view, so that no body is cut
    small = [dict(axes=[1, 2, 3], camera=small_cam), dict(axes=[0, 1, 3], camera=small_cam),
             dict(axes=[0, 1, 2], camera=small_cam)]
    gap = 6
    spec = dict(w=W, h=HM + gap + HS, main=dict(x=0, y=0, w=W, h=HM), pack="lihd/data/4d_ralker_s7.json", view=view,
                panels=[dict(x=i * ws + (gap if i else 0), y=HM + gap, w=ws - gap, h=HS, view=v) for i, v in enumerate(small)])
    times = times_between(t0, t1, fps)
    frames = await cap.frames(spec, times)
    ramp = await cap.page.evaluate("LIHD.RAMP")
    f_big, f_small = font(28), font(25)
    labels = ["x as colour", "z as colour", "w as colour (top)"]      # each small view leaves out this axis
    out = []
    top = 46                      # a band above the views for the title and the colour key
    for frame in frames:
        im = Image.new("RGB", (W, frame.size[1] + top), PAPER)
        im.paste(frame, (0, top))
        d = ImageDraw.Draw(im)
        d.rectangle([0, top + HM, W, top + HM + gap], fill=PAPER)
        d.text((14, 6), "x, z and w (up) drawn; y as colour", font=f_big, fill=INK)
        ramp_legend(d, W - 250, 8, 120, 14, ramp, "\u2212y", "+y", f_big)
        for i, lab in enumerate(labels):
            label(d, (i * ws + (gap if i else 0) + 12, top + HM + gap + 8), lab, f_small, INK, pad=3)
        out.append(im)
    out = crossfade_loop(out, fade)
    save_frames(out, keep, "ralker_4D_views")
    return encode_gif(out, MEDIA / "ralker_4D_views.gif", fps=fps, colours=96, dither="none")


# ------------------------------------------------------------------------------------ all 32 champions

SEEDS_MAIN = (42, 7, 123, 2026, 2718)
SEEDS_PEN = (42, 7, 123)


def pack_of(dim, seed, campaign, manifest):
    """The pack id of a champion, from viewers/lihd/data/manifest_all32.json."""
    for b in manifest:
        if b["dim"] == dim and b["seed"] == seed and b["campaign"] == campaign:
            return "lihd/data/%s.json" % b["id"]
    raise KeyError((dim, seed, campaign))


async def all_champions(cap, keep):
    import json
    raw = json.loads((VIEWERS / "lihd" / "data" / "manifest_all32.json").read_text())
    manifest = raw["bodies"] if isinstance(raw, dict) else raw
    T, L, TOP = 110, 56, 44           # tile size, left label column, header band
    fps, t0, t1, fade = 10, 2.0, 6.5, 3
    times = times_between(t0, t1, fps)
    cols = [(s, "main") for s in SEEDS_MAIN] + [(s, "pen") for s in SEEDS_PEN]
    W, H = L + T * len(cols) + 8, TOP + T * 4
    grid = {}
    for dim in (2, 3, 4, 5):
        for c, (seed, camp) in enumerate(cols):
            view = body_view(dim)
            view["camera"] = dict(az=0, el=6, dist=3.0) if dim == 2 else dict(az=24, el=20, dist=3.3)
            spec = dict(w=2 * T, h=2 * T, main=dict(x=0, y=0, w=2 * T, h=2 * T), pack=pack_of(dim, seed, camp, manifest), view=view)
            fr = await cap.frames(spec, times)
            grid[dim, c] = [f.resize((T, T), Image.LANCZOS) for f in fr]
        print("  drew the", dim, "D row", flush=True)
    f_row, f_head = font(30), font(30, bold=False)
    out = []
    for k in range(len(times)):
        im = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(im)
        d.text((L + 2, 6), "main runs", font=f_head, fill=INK)
        d.text((L + 5 * T + 10, 6), "rolling penalised", font=f_head, fill=INK)
        d.line([(L + 5 * T + 3, TOP - 6), (L + 5 * T + 3, H)], fill=GREY, width=2)
        for r, dim in enumerate((2, 3, 4, 5)):
            d.text((6, TOP + r * T + T // 2 - 18), "%dD" % dim, font=f_row, fill=DIM_COLOURS[dim])
            for c in range(len(cols)):
                x = L + c * T + (8 if c >= 5 else 0)
                im.paste(grid[dim, c][k], (x, TOP + r * T))
        out.append(im)
    out = crossfade_loop(out, fade)
    save_frames(out, keep, "all_champions")
    return encode_gif(out, MEDIA / "all_champions.gif", fps=fps, colours=64, dither="none")


# ------------------------------------------------------------------------------- the page itself

async def viewer_tabs(cap, keep):
    """Screenshots of the interactive page while it plays: the landing page, then two tabs."""
    # 1000 px: wide enough for the page's full layout; GitHub shows the GIF about 830 px wide
    page = await cap.browser.new_page(viewport={"width": 1000, "height": 680})
    shots = []
    for anchor, n, wait in (("#home", 6, 400), ("#4d_ralker", 20, 120), ("#5d_ralker", 20, 120)):
        await page.goto(cap.base + "life-in-higher-dims.html" + anchor)
        await page.wait_for_timeout(4000)
        for _ in range(n):
            png = await page.screenshot()
            shots.append(Image.open(io.BytesIO(png)).convert("RGB"))
            await page.wait_for_timeout(wait)
        print("  captured", anchor, flush=True)
    await page.close()
    save_frames(shots, keep, "viewer_tabs")
    return encode_gif(shots, MEDIA / "viewer_tabs.gif", fps=6, colours=256, dither="none")


CLIPS = dict(hero_champions=hero_champions, ralker_4D_views=ralker_4D_views,
             all_champions=all_champions, viewer_tabs=viewer_tabs)


async def run(names, keep, label_px):
    async with Capture(label_px=label_px) as cap:
        for name in names:
            print("drawing", name, flush=True)
            out = await CLIPS[name](cap, keep)
            print("wrote", out.relative_to(ROOT), "(%.2f MB)" % (out.stat().st_size / 1e6), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(CLIPS), help="draw only these animations")
    ap.add_argument("--keep-frames", help="also save the frames of every animation as PNG files in this folder")
    ap.add_argument("--label-px", type=int, default=22, help="font size of the distance labels on the floor")
    a = ap.parse_args()
    asyncio.run(run(a.only or list(CLIPS), a.keep_frames, a.label_px))


if __name__ == "__main__":
    main()
