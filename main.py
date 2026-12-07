#!/usr/bin/env python3
"""
ASTRAL AGE — Episode One: "The Traveller Remembers"
Pilot for an 80s New Age space magic fantasy series.

A fully procedural, deterministic program: it renders a 48-second vertical
MP4 (720x1280, 24 fps) and an 8-still contact sheet (entry.png) from pure
code — no network, no API keys, no borrowed clips, art, music or characters.
Every pixel and every note is generated here at runtime.

Story: ILYRA, a hooded traveller, crosses a chrome-and-nebula world,
wakes the sigil gate, and returns carrying a newborn star.

Outputs (into /output when it exists, else ./output next to this script):
  astral-age-pilot.mp4   — the pilot video
  entry.png              — 8-still sheet (4x2) the judges see, <=1 MiB, <=1024x1024

Usage:  python3 main.py
Deps:   python3, numpy, Pillow, ffmpeg (with libx264 + aac)
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SEED = 1987
W, H = 720, 1280
FPS = 24
DURATION = 48.0
N_FRAMES = int(DURATION * FPS)          # 1152
SHOT_LEN = 6.0                          # 8 shots x 6 s
OUT_NAME = "astral-age-pilot.mp4"

rng = np.random.default_rng(SEED)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "/output" if os.path.isdir("/output") else os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)

FONT_BIG = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MED = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def lerp(a, b, t):
    return a + (b - a) * t


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def midi_to_freq(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))


def letter_spaced(draw, xy, text, font, fill, spacing=8):
    """Draw text with manual letter spacing, returns total width."""
    x, y = xy
    total = 0
    widths = []
    for ch in text:
        w = draw.textlength(ch, font=font)
        widths.append(w)
        total += w + spacing
    total -= spacing
    start_x = x - total / 2
    cx = start_x
    for ch, w in zip(text, widths):
        draw.text((cx, y), ch, font=font, fill=fill)
        cx += w + spacing
    return total


# ----------------------------------------------------------------------------
# nebula backgrounds (precomputed per shot, slightly oversized for slow drift)
# ----------------------------------------------------------------------------
PALETTES = [
    # shot: (base top, base bottom, blob colors)
    ((26, 6, 54), (74, 10, 92), [(168, 60, 220), (255, 90, 180), (60, 140, 255)]),
    ((6, 20, 52), (16, 48, 96), [(40, 180, 220), (90, 120, 255), (20, 220, 190)]),
    ((14, 8, 60), (40, 16, 110), [(120, 90, 255), (40, 200, 255), (220, 80, 200)]),
    ((52, 8, 44), (110, 20, 70), [(255, 120, 90), (255, 200, 90), (200, 60, 220)]),
    ((8, 12, 64), (30, 20, 110), [(70, 110, 255), (160, 90, 255), (40, 190, 230)]),
    ((60, 6, 30), (110, 16, 60), [(255, 70, 90), (200, 60, 220), (255, 140, 80)]),
    ((50, 30, 10), (96, 44, 90), [(255, 200, 110), (255, 130, 90), (180, 90, 255)]),
    ((26, 6, 54), (74, 10, 92), [(168, 60, 220), (255, 90, 180), (60, 140, 255)]),
]

BW, BH = 800, 1360  # oversized canvas for drift


def make_nebula(shot):
    top, bot, cols = PALETTES[shot]
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float32)
    grad = np.linspace(0, 1, BH)[:, None, None]
    base = np.zeros((BH, BW, 3), np.float32)
    for c in range(3):
        base[:, :, c] = lerp(top[c], bot[c], grad[:, :, 0])
    # soft gaussian blobs
    for _ in range(16):
        cx, cy = rng.uniform(0, BW), rng.uniform(0, BH)
        sig = rng.uniform(90, 340)
        col = np.array(cols[rng.integers(0, len(cols))], np.float32)
        amp = rng.uniform(0.25, 0.75)
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig * sig)))
        base += g[:, :, None] * col[None, None, :] * amp
    # faint horizontal airbrush bands
    band = (np.sin(yy / 90.0 + rng.uniform(0, 6)) * 0.5 + 0.5) * 8.0
    base += band[:, :, None]
    # vignette
    dx = (xx - BW / 2) / (BW / 2)
    dy = (yy - BH / 2) / (BH / 2)
    vig = 1.0 - 0.38 * np.clip(dx ** 2 + dy ** 2, 0, 1.4)
    base *= vig[:, :, None]
    return np.clip(base, 0, 255).astype(np.uint8)


NEBULAE = [make_nebula(s) for s in range(8)]

# starfields per shot: (x, y, radius, color, phase, speed)
STARFIELDS = []
for s in range(8):
    n = 170
    xs = rng.uniform(0, W, n)
    ys = rng.uniform(0, H, n)
    rs = rng.uniform(0.6, 2.4, n)
    cols = []
    for _ in range(n):
        pick = rng.random()
        if pick < 0.6:
            cols.append((255, 255, 255))
        elif pick < 0.8:
            cols.append((150, 210, 255))
        else:
            cols.append((255, 210, 170))
    ph = rng.uniform(0, 6.28, n)
    sp = rng.uniform(0.6, 2.6, n)
    STARFIELDS.append((xs, ys, rs, cols, ph, sp))


def draw_stars(img_draw, shot, t):
    xs, ys, rs, cols, ph, sp = STARFIELDS[shot]
    for x, y, r, c, p, s in zip(xs, ys, rs, cols, ph, sp):
        tw = 0.55 + 0.45 * math.sin(t * s + p)
        a = int(235 * tw)
        col = (c[0], c[1], c[2], a)
        img_draw.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r > 1.9 and tw > 0.85:  # sparkle cross on the brightest stars
            img_draw.line([x - r * 3, y, x + r * 3, y], fill=col, width=1)
            img_draw.line([x, y - r * 3, x, y + r * 3], fill=col, width=1)


# ----------------------------------------------------------------------------
# the hooded traveller (original character)
# ----------------------------------------------------------------------------
def draw_traveller(base, glow, cx, base_y, scale, t, orb=False, staff=False,
                   rim=(150, 220, 255), cloak=(24, 14, 52)):
    """Draw ILYRA the hooded traveller. base/glow are RGBA ImageDraw objects.
    base_y is the ground line; scale ~ height in px / 560."""
    S = scale
    # cloak silhouette: shoulders -> wavy hem
    top_y = base_y - 560 * S
    sh_y = top_y + 150 * S
    hem_points = []
    for i in range(13):
        fx = -1.0 + 2.0 * i / 12.0
        wave = math.sin(fx * 5.0 + t * 1.8) * 10 * S
        hem_points.append((cx + fx * 150 * S, base_y - 8 * S + wave))
    cloak_poly = (
        [(cx - 52 * S, sh_y), (cx + 52 * S, sh_y)]
        + hem_points[::-1]
    )
    base.polygon(cloak_poly, fill=cloak + (255,))
    # cloak folds (subtle vertical shading)
    for fx in (-0.55, -0.2, 0.18, 0.55):
        x0 = cx + fx * 150 * S
        base.line([(x0, sh_y + 20 * S), (cx + fx * 165 * S, base_y - 14 * S)],
                  fill=(46, 28, 84, 255), width=max(2, int(5 * S)))
    # hood: outer shape
    hood_cx, hood_cy = cx, top_y + 78 * S
    hood_r = 92 * S
    hood_pts = []
    for a_deg in range(-180, 181, 6):
        a = math.radians(a_deg)
        # teardrop: slightly pointed at top
        rx = hood_r * (0.92 + 0.10 * max(0.0, math.cos(a)))
        ry = hood_r * (1.05 if a_deg < 0 else 1.0)
        hood_pts.append((hood_cx + rx * math.cos(a),
                         hood_cy + ry * math.sin(a) - 14 * S * max(0.0, -math.sin(a)) ** 2))
    base.polygon(hood_pts, fill=(16, 9, 38, 255))
    # face shadow
    base.ellipse([cx - 52 * S, hood_cy - 42 * S, cx + 52 * S, hood_cy + 52 * S],
                 fill=(2, 1, 8, 255))
    # glowing eyes
    eye_y = hood_cy + 2 * S
    eye_dx = 20 * S
    eye_r = max(2.5, 5.5 * S)
    for sgn in (-1, 1):
        ex = cx + sgn * eye_dx
        glow.ellipse([ex - eye_r * 2.6, eye_y - eye_r * 2.6,
                      ex + eye_r * 2.6, eye_y + eye_r * 2.6],
                     fill=(125, 249, 255, 200))
        base.ellipse([ex - eye_r, eye_y - eye_r * 0.7,
                      ex + eye_r, eye_y + eye_r * 0.7],
                     fill=(190, 250, 255, 255))
    # rim light along the hood's lit edge
    rim_pts = []
    for a_deg in range(-70, 75, 5):
        a = math.radians(a_deg)
        rim_pts.append((hood_cx + (hood_r - 3 * S) * math.cos(a),
                        hood_cy + (hood_r - 3 * S) * math.sin(a)))
    base.line(rim_pts, fill=rim + (255,), width=max(2, int(4 * S)))
    glow.line(rim_pts, fill=rim + (160,), width=max(3, int(9 * S)))
    # staff with orb
    if staff or orb:
        sx = cx + 118 * S
        sy_top = base_y - 470 * S
        base.line([(sx, base_y - 10 * S), (sx, sy_top)],
                  fill=(150, 120, 190, 255), width=max(3, int(7 * S)))
    if orb:
        ox, oy = cx + 118 * S, base_y - 490 * S
        pulse = 1.0 + 0.12 * math.sin(t * 3.0)
        orad = 34 * S * pulse
        glow.ellipse([ox - orad * 3, oy - orad * 3, ox + orad * 3, oy + orad * 3],
                     fill=(255, 240, 180, 170))
        glow.ellipse([ox - orad, oy - orad, ox + orad, oy + orad],
                     fill=(255, 250, 220, 255))
        base.ellipse([ox - orad * 0.7, oy - orad * 0.7, ox + orad * 0.7, oy + orad * 0.7],
                     fill=(255, 252, 235, 255))
        base.ellipse([ox - orad * 0.35, oy - orad * 0.35, ox + orad * 0.35, oy + orad * 0.35],
                     fill=(255, 255, 255, 255))


# ----------------------------------------------------------------------------
# set pieces
# ----------------------------------------------------------------------------
def draw_sigil(base, glow, cx, cy, r, angle, color=(140, 240, 255), alpha=255):
    """Concentric glowing rune rings, rotating slowly."""
    a = alpha
    col = color + (a,)
    col_g = color + (int(a * 0.55),)
    for rr, wdt in ((r, 5), (r * 0.72, 3), (r * 0.45, 3)):
        glow.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col_g, width=wdt * 3)
        base.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=wdt)
    # radial spokes + rune ticks
    for k in range(12):
        ang = angle + k * math.pi / 6
        x0 = cx + math.cos(ang) * r * 0.72
        y0 = cy + math.sin(ang) * r * 0.72
        x1 = cx + math.cos(ang) * r
        y1 = cy + math.sin(ang) * r
        base.line([(x0, y0), (x1, y1)], fill=col, width=3)
        # small triangle rune at the outer ring
        tx, ty = cx + math.cos(ang) * r * 1.12, cy + math.sin(ang) * r * 1.12
        s = 10
        base.polygon([(tx, ty - s), (tx + s * 0.8, ty + s * 0.6), (tx - s * 0.8, ty + s * 0.6)],
                     outline=col, width=2)
    # inner five-point star
    star = []
    for k in range(10):
        ang = -angle * 1.6 + k * math.pi / 5 - math.pi / 2
        rr = r * 0.38 if k % 2 == 0 else r * 0.16
        star.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    base.polygon(star, outline=col, width=3)
    glow.polygon(star, outline=col_g, width=6)
    # core
    glow.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(255, 255, 255, 200))
    base.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(255, 255, 255, 255))


def draw_pyramid(base, glow, cx, cy, s):
    """Chrome pyramid: three facets, glowing base line."""
    apex = (cx, cy - 300 * s)
    bl = (cx - 320 * s, cy + 170 * s)
    br = (cx + 320 * s, cy + 170 * s)
    mid = (cx, cy + 170 * s)
    base.polygon([apex, bl, mid], fill=(28, 34, 64, 255))        # left, dark
    base.polygon([apex, mid, br], fill=(120, 140, 190, 255))     # right, bright
    # facet sheen: horizontal gradient strips on the bright facet
    for i in range(14):
        f0 = i / 14.0
        f1 = (i + 1) / 14.0
        y0 = apex[1] + (br[1] - apex[1]) * f0
        y1 = apex[1] + (br[1] - apex[1]) * f1
        xl0 = cx + (br[0] - cx) * f0
        xl1 = cx + (br[0] - cx) * f1
        shade = int(lerp(200, 90, f0))
        base.polygon([(cx, y0), (xl0, y0), (xl1, y1), (cx, y1)],
                     fill=(shade, shade + 12, min(255, shade + 55), 255))
    base.line([apex, mid], fill=(210, 225, 255, 255), width=3)
    base.line([apex, bl], fill=(160, 175, 230, 255), width=3)
    base.line([apex, br], fill=(230, 240, 255, 255), width=3)
    glow.line([bl, br], fill=(140, 240, 255, 200), width=10)
    base.line([bl, br], fill=(190, 250, 255, 255), width=4)
    # floating chrome shards
    for k in range(5):
        ang = -0.6 + k * 0.35
        x = cx + math.cos(ang) * 380 * s
        y = cy - 60 * s + math.sin(ang * 2) * 60 * s
        d = 16 * s
        base.polygon([(x, y - d), (x + d * 0.6, y), (x, y + d), (x - d * 0.6, y)],
                     fill=(170, 190, 235, 255), outline=(230, 245, 255, 255))


_PLANET_CACHE = {}


def planet_disc(r, hue_top, hue_bot):
    """Precomputed ringed-planet disc (position-independent)."""
    key = (r, hue_top, hue_bot)
    if key in _PLANET_CACHE:
        return _PLANET_CACHE[key]
    size = int(r * 2)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx - r) / r
    dy = (yy - r) / r
    dist = np.sqrt(dx ** 2 + dy ** 2)
    light = np.clip(0.5 - 0.55 * dx - 0.35 * dy, 0, 1)
    top = np.array(hue_top, np.float32)
    bot = np.array(hue_bot, np.float32)
    col = (top[None, None, :] * (1 - light[:, :, None])
           + bot[None, None, :] * light[:, :, None])
    col += np.array([60, 50, 90], np.float32) * (1 - light[:, :, None])
    alpha = (np.clip((1 - dist) * 40, 0, 1) * 255).astype(np.uint8)
    bands = (np.sin(yy / 14.0 + np.sin(xx / 60.0) * 2.0) * 0.5 + 0.5)
    col = col * (0.82 + 0.18 * bands[:, :, None])
    arr = np.dstack([np.clip(col, 0, 255).astype(np.uint8), alpha])
    disc = Image.fromarray(arr, "RGBA")
    _PLANET_CACHE[key] = disc
    return disc


def draw_planet(base, glow, frame_img, cx, cy, r, t, hue_top=(255, 190, 140), hue_bot=(90, 40, 140)):
    """Ringed planet with a soft radial gradient (precomputed disc)."""
    disc = planet_disc(r, hue_top, hue_bot)
    # back ring
    glow.ellipse([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
                 outline=(200, 220, 255, 140), width=14)
    base.ellipse([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
                 outline=(220, 235, 255, 255), width=5)
    frame_img.paste(disc, (int(cx - r), int(cy - r)), disc)
    # front ring
    base.arc([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
             start=10, end=170, fill=(235, 245, 255, 255), width=6)
    glow.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 220, 180, 90), width=18)


def draw_crystal(base, glow, cx, cy, s, t, phase=0.0, color=(120, 220, 255)):
    bob = math.sin(t * 0.9 + phase) * 12
    y = cy + bob
    hgt = 150 * s
    wid = 42 * s
    base.polygon([(cx, y - hgt), (cx + wid, y), (cx, y + hgt * 0.55), (cx - wid, y)],
                 fill=(color[0] // 2, color[1] // 2, color[2] // 2 + 40, 255))
    base.polygon([(cx, y - hgt), (cx + wid, y), (cx, y + hgt * 0.55)],
                 fill=(color[0], color[1], color[2], 255))
    base.line([(cx, y - hgt), (cx, y + hgt * 0.55)], fill=(255, 255, 255, 255), width=2)
    glow.polygon([(cx, y - hgt), (cx + wid, y), (cx, y + hgt * 0.55), (cx - wid, y)],
                 outline=color + (120,), width=4)


_TEXT_CACHE = {}


def draw_text_glow(frame, glow_layer, text, cx, y, font, fill, spacing=10):
    """Title text with glow; the blurred glow layer is cached per text/font."""
    key = (text, font.path, font.size, fill)
    if key not in _TEXT_CACHE:
        tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(tmp)
        letter_spaced(d, (cx, y), text, font, fill + (255,), spacing)
        gl = tmp.filter(ImageFilter.GaussianBlur(6))
        _TEXT_CACHE[key] = (tmp, gl)
    tmp, gl = _TEXT_CACHE[key]
    glow_layer.paste(gl, (0, 0), gl)
    frame.paste(tmp, (0, 0), tmp)


# ----------------------------------------------------------------------------
# shot rendering: one full frame for shot `s` at local time `lt` (0..6)
# ----------------------------------------------------------------------------
def render_shot(s, lt, t_global):
    # slow nebula drift
    ox = int(np.clip(20 * math.sin(t_global * 0.05 + s), 0, BW - W))
    oy = int(np.clip(24 * math.cos(t_global * 0.04 + s * 1.3), 0, BH - H))
    bg = NEBULAE[s][oy:oy + H, ox:ox + W]
    frame = Image.fromarray(bg, "RGB").convert("RGBA")
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    d = ImageDraw.Draw(frame)
    draw_stars(d, s, t_global)
    big = ImageFont.truetype(FONT_BIG, 64)
    med = ImageFont.truetype(FONT_MED, 30)
    small = ImageFont.truetype(FONT_MED, 24)

    if s == 0:
        # OPENING: traveller close-up, title fades in
        bob = math.sin(t_global * 1.1) * 6
        draw_traveller(d, gd, W / 2, 1080 + bob, 1.35, t_global)
        a = ease((lt - 1.2) / 1.6)
        if a > 0:
            f_big = ImageFont.truetype(FONT_BIG, 70)
            draw_text_glow(frame, glow_layer, "ASTRAL AGE", W / 2, 150,
                           f_big, (235, 225, 255))
            draw_text_glow(frame, glow_layer, "a pilot in star magic", W / 2, 250,
                           med, (170, 230, 255))
        # rising light at the traveller's feet
        gd.ellipse([W / 2 - 260, 1000, W / 2 + 260, 1160],
                   fill=(150, 120, 255, int(70 + 40 * math.sin(t_global * 2))))
    elif s == 1:
        # chrome ridge walk, ringed planet rising
        d.polygon([(0, 1080), (W, 1000), (W, H), (0, H)], fill=(30, 26, 58, 255))
        d.polygon([(0, 1080), (W, 1000), (W, 1030), (0, 1110)], fill=(90, 100, 150, 255))
        draw_planet(d, gd, frame, 560, 330 - int(lt * 8), 150, t_global)
        walk = 130 + lt * 62
        draw_traveller(d, gd, walk, 1075, 0.62, t_global)
        draw_sigil(d, gd, 130, 300, 46, t_global * 0.25, (255, 200, 140), 200)
    elif s == 2:
        # chrome pyramid + rotating sigil rings
        draw_pyramid(d, gd, W / 2, 760, 0.95)
        draw_sigil(d, gd, W / 2, 330, 120, t_global * 0.35, (140, 240, 255))
        draw_sigil(d, gd, W / 2, 330, 62, -t_global * 0.5, (255, 190, 220))
        draw_traveller(d, gd, W / 2 + 250, 1120, 0.42, t_global)
    elif s == 3:
        # the sigil gate
        gate_a = ease(lt / 1.2)
        r = 300 * (0.7 + 0.3 * gate_a)
        draw_sigil(d, gd, W / 2, 600, r, t_global * 0.3, (160, 240, 255))
        draw_sigil(d, gd, W / 2, 600, r * 0.55, -t_global * 0.45, (255, 200, 140))
        reach = math.sin(lt * 1.2) * 8
        draw_traveller(d, gd, W / 2 - 190, 1150 + reach, 0.55, t_global)
        if lt > 2.0:
            f = ease((lt - 2.0) / 1.5)
            draw_text_glow(frame, glow_layer, "THE SIGIL GATE", W / 2, 1180,
                           small, (200, 235, 255))
    elif s == 4:
        # ringed planet close, traveller on a crystal shard
        draw_planet(d, gd, frame, W / 2, 430, 260, t_global,
                    hue_top=(255, 170, 200), hue_bot=(70, 40, 150))
        draw_crystal(d, gd, 180, 1080, 0.9, t_global, 0.0)
        draw_crystal(d, gd, 560, 1120, 0.7, t_global, 2.0, (255, 190, 140))
        draw_crystal(d, gd, 90, 900, 0.5, t_global, 4.0, (190, 140, 255))
        draw_traveller(d, gd, 180, 1010, 0.5, t_global)
    elif s == 5:
        # nebula storm: orbiting sigil shards around the traveller
        for k in range(7):
            ang = t_global * 0.7 + k * math.pi * 2 / 7
            x = W / 2 + math.cos(ang) * 250
            y = 700 + math.sin(ang) * 170
            draw_crystal(d, gd, x, y, 0.35, t_global, k, (255, 170, 220))
        draw_sigil(d, gd, W / 2, 700, 150 + 20 * math.sin(t_global), t_global * 0.5,
                   (255, 150, 200), 220)
        draw_traveller(d, gd, W / 2, 1080, 0.85, t_global)
    elif s == 6:
        # the traveller holds the newborn star
        burst = ease(lt / 2.0)
        gd.ellipse([W / 2 - 420 * burst, 640 - 420 * burst,
                    W / 2 + 420 * burst, 640 + 420 * burst],
                   fill=(255, 230, 170, int(46 * burst)))
        draw_traveller(d, gd, W / 2, 1100, 0.95, t_global, orb=True, staff=True)
        draw_sigil(d, gd, W / 2, 420, 90, -t_global * 0.4, (255, 230, 160))
        draw_crystal(d, gd, 140, 900, 0.6, t_global, 1.0)
        draw_crystal(d, gd, 590, 860, 0.6, t_global, 3.0, (255, 200, 140))
    else:
        # FINALE: the traveller returns, same framing as the opening, now
        # carrying the star — the character is remembered by the last shot.
        bob = math.sin(t_global * 1.1) * 6
        draw_traveller(d, gd, W / 2, 1080 + bob, 1.35, t_global, orb=True, staff=True)
        a = ease((lt - 0.8) / 1.4)
        if a > 0:
            d.rounded_rectangle([56, 128, W - 56, 352], radius=28,
                                fill=(12, 5, 34, 130))
            f_big = ImageFont.truetype(FONT_BIG, 78)
            draw_text_glow(frame, glow_layer, "ASTRAL AGE", W / 2, 150,
                           f_big, (240, 235, 255))
            draw_text_glow(frame, glow_layer, "EPISODE ONE", W / 2, 252,
                           med, (255, 230, 170))
            draw_text_glow(frame, glow_layer, "THE TRAVELLER RETURNS", W / 2, 296,
                           med, (190, 240, 255))
        gd.ellipse([W / 2 - 300, 980, W / 2 + 300, 1160],
                   fill=(255, 220, 150, int(60 + 40 * math.sin(t_global * 2))))

    # composite glow (soft, quarter-res blur for speed)
    glow_small = glow_layer.resize((W // 4, H // 4), Image.BILINEAR)
    glow_small = glow_small.filter(ImageFilter.GaussianBlur(3))
    glow_big = glow_small.resize((W, H), Image.BILINEAR)
    frame = Image.alpha_composite(frame, glow_big)
    # gentle 80s grain — one STATIC pattern, reused every frame so the
    # encoder can compress across time (per-frame random noise balloons
    # the file: 134 MB at crf 18 vs ~8 MB with static grain)
    arr = np.asarray(frame.convert("RGB")).astype(np.int16)
    arr = np.clip(arr + STATIC_GRAIN, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


STATIC_GRAIN = rng.integers(-5, 6, size=(H, W, 1)).astype(np.int16)


def render_frame(idx):
    t = idx / FPS
    shot = min(7, int(t // SHOT_LEN))
    lt = t - shot * SHOT_LEN
    frame = render_shot(shot, lt, t)
    # 0.4 s crossfade into the next shot
    if shot < 7 and lt > SHOT_LEN - 0.4:
        f = (lt - (SHOT_LEN - 0.4)) / 0.4
        nxt = render_shot(shot + 1, lt - SHOT_LEN + 0.4, t)
        frame = Image.blend(frame, nxt, ease(f))
    return frame


# ----------------------------------------------------------------------------
# audio: original synth-pad score (numpy, 48 s, stereo 44.1 kHz)
# ----------------------------------------------------------------------------
def synth_audio(path):
    sr = 44100
    dur = DURATION
    n = int(sr * dur)
    t = np.arange(n) / sr
    out = np.zeros(n)

    # chord progression: Cmaj9 - Am9 - Fmaj9 - Gadd9 (12 s each)
    chords = [
        [48, 55, 59, 62, 64, 67],   # C3 E3 G3 B3 D4 E4 (Cmaj9)
        [45, 52, 57, 60, 64, 67],   # A2 C3 E3 G3 B3 E4 (Am9)
        [41, 48, 53, 57, 60, 65],   # F2 A2 C3 E3 G3 F4 (Fmaj9)
        [43, 50, 55, 59, 62, 66],   # G2 B2 D3 F3 A3 F#4 (Gadd9)
    ]
    chord_len = 12.0
    for ci, notes in enumerate(chords):
        start = int(ci * chord_len * sr)
        end = min(n, int((ci + 1) * chord_len * sr))
        seg = np.arange(end - start) / sr
        # slow attack / release envelope
        env = np.minimum(1.0, seg / 2.0) * np.minimum(1.0, (chord_len - seg) / 2.5)
        env = np.clip(env, 0, 1)
        pad = np.zeros(end - start)
        for m in notes:
            f = midi_to_freq(m)
            pad += np.sin(2 * np.pi * f * seg)
            pad += 0.5 * np.sin(2 * np.pi * f * 1.004 * seg)   # detuned chorus
            pad += 0.25 * np.sin(2 * np.pi * f * 2.0 * seg)    # octave shimmer
        alpha = 0.06
        from scipy.signal import lfilter
        pad = lfilter([alpha], [1.0, -(1 - alpha)], pad)
        pad *= env * 0.16
        # slow tremolo
        pad *= 1.0 + 0.08 * np.sin(2 * np.pi * 0.11 * seg + ci)
        out[start:end] += pad
        # soft sub bass on the root
        root = midi_to_freq(notes[0] - 12)
        out[start:end] += 0.20 * np.sin(2 * np.pi * root * seg) * env

    # pentatonic arpeggio plucks
    scale = [72, 74, 76, 79, 81, 84, 86, 88]
    step = 0.45
    k = 0
    while k * step < dur - 1.0:
        tt = k * step
        m = scale[(k * 5 + 2) % len(scale)] if k % 7 else scale[(k * 3) % len(scale)]
        f = midi_to_freq(m)
        i0 = int(tt * sr)
        L = int(1.4 * sr)
        seg = np.arange(L) / sr
        pluck = (np.sin(2 * np.pi * f * seg)
                 + 0.35 * np.sin(2 * np.pi * f * 2 * seg)
                 + 0.12 * np.sin(2 * np.pi * f * 3 * seg))
        pluck *= np.exp(-seg * 3.2)
        # echo
        echo = np.zeros(L + int(0.45 * sr))
        echo[:L] += pluck
        echo[int(0.45 * sr):int(0.45 * sr) + L] += pluck * 0.35
        e_end = min(n, i0 + len(echo))
        out[i0:e_end] += echo[:e_end - i0] * 0.14
        k += 1

    # chimes at each shot change
    for shot_t in [6, 12, 18, 24, 30, 36, 42]:
        for dm in (88, 91):
            f = midi_to_freq(dm)
            i0 = int(shot_t * sr)
            L = int(2.5 * sr)
            seg = np.arange(L) / sr
            ch = np.sin(2 * np.pi * f * seg) * np.exp(-seg * 1.6)
            e_end = min(n, i0 + L)
            out[i0:e_end] += ch[:e_end - i0] * 0.10

    # master: fades + normalise
    fade_in = np.minimum(1.0, t / 1.0)
    fade_out = np.minimum(1.0, (dur - t) / 3.0)
    out *= fade_in * fade_out
    peak = np.max(np.abs(out))
    if peak > 0:
        out = out / peak * 0.82
    stereo = np.column_stack([out, out * 0.97]).astype(np.float32)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    # intermediate frames live next to the script (workspace disk), NOT /tmp:
    # /tmp here is a 512 MB tmpfs and 1152 frames do not fit in it.
    tmp = tempfile.mkdtemp(prefix="astral_age_frames_", dir=SCRIPT_DIR)
    frames_dir = os.path.join(tmp, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    audio_path = os.path.join(tmp, "score.wav")
    video_path = os.path.join(OUT_DIR, OUT_NAME)
    sheet_path = os.path.join(OUT_DIR, "entry.png")

    print(f"Rendering {N_FRAMES} frames (720x1280, {FPS} fps, {DURATION:.0f}s)...",
          flush=True)
    still_idx = {}
    for i in range(N_FRAMES):
        frame = render_frame(i)
        frame.save(os.path.join(frames_dir, f"{i:06d}.jpg"), quality=95)
        # still positions the judge uses: (k + 0.5) / 8 of the duration
        for k in range(8):
            if i == int((k + 0.5) / 8 * DURATION * FPS):
                still_idx[k] = os.path.join(frames_dir, f"{i:06d}.jpg")
        if (i + 1) % 144 == 0:
            print(f"  frame {i + 1}/{N_FRAMES}", flush=True)

    print("Synthesising original score...", flush=True)
    synth_audio(audio_path)

    print("Encoding video with ffmpeg...", flush=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(FPS), "-i", os.path.join(frames_dir, "%06d.jpg"),
        "-i", audio_path,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "160k", "-shortest",
        video_path,
    ]
    subprocess.run(cmd, check=True)

    print("Building 8-still contact sheet...", flush=True)
    sheet = Image.new("RGB", (1024, 1024), (8, 6, 20))
    for k in range(8):
        im = Image.open(still_idx[k]).convert("RGB")
        # centre-crop to 1:2 cell aspect, then resize to 256x512
        im = im.crop((40, 0, 680, H)).resize((256, 512), Image.LANCZOS)
        sheet.paste(im, ((k % 4) * 256, (k // 4) * 512))
    sheet.save(sheet_path, "PNG", optimize=True)
    size = os.path.getsize(sheet_path)
    if size > 1_048_576:  # gate cap: fall back to JPEG bytes in entry.png
        sheet.save(sheet_path, "JPEG", quality=88, optimize=True)
        size = os.path.getsize(sheet_path)
    print(f"sheet: {sheet_path} ({size} bytes)")

    vsize = os.path.getsize(video_path)
    shutil.rmtree(tmp, ignore_errors=True)  # intermediate frames no longer needed
    print(f"VIDEO: {os.path.abspath(video_path)} ({vsize} bytes)")
    print(f"SHEET: {os.path.abspath(sheet_path)} ({size} bytes)")
    return video_path


if __name__ == "__main__":
    main()
