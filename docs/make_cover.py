"""Textless cover: a loop of three agents (magnifying glass, scales, open book) above a CPU chip.

    python3 docs/make_cover.py       # writes docs/devto-cover.<hash>.jpg and docs/builder-cover.<hash>.jpg
"""

import hashlib
import math
import pathlib

from PIL import Image, ImageDraw

SURFACE = (26, 26, 25)
TILE = (40, 40, 38)
PAPER = (236, 233, 222)
MUTED = (128, 127, 120)
BLUE = (57, 135, 229)
ORANGE = (217, 89, 38)
GREEN = (46, 125, 82)
GOLD = (201, 162, 39)
CHIP = (58, 58, 55)

S = 2
OUT = pathlib.Path(__file__).parent


def arrow_arc(d, cx, cy, r, a0, a1, color, w, back=False):
    """An arc from a0 to a1 degrees (clockwise in image space) with a head at a1, or at a0 when back."""
    d.arc([cx - r, cy - r, cx + r, cy + r], a0, a1, fill=color, width=w)
    t = math.radians(a0 if back else a1)
    px, py = cx + r * math.cos(t), cy + r * math.sin(t)
    sgn = -1 if back else 1
    tx, ty = -math.sin(t) * sgn, math.cos(t) * sgn  # direction of travel
    nx, ny = math.cos(t), math.sin(t)
    L = w * 3.2
    d.polygon(
        [(px + tx * L, py + ty * L), (px + nx * L * 0.7, py + ny * L * 0.7), (px - nx * L * 0.7, py - ny * L * 0.7)],
        fill=color,
    )


def magnifier(d, x, y, u):
    d.ellipse([x - 70 * u, y - 70 * u, x + 70 * u, y + 70 * u], fill=TILE, outline=BLUE, width=int(8 * u))
    r = 24 * u
    d.ellipse([x - r - 8 * u, y - r - 8 * u, x + r - 8 * u, y + r - 8 * u], outline=PAPER, width=int(7 * u))
    d.line([x + 10 * u, y + 10 * u, x + 32 * u, y + 32 * u], fill=PAPER, width=int(10 * u))


def scales(d, x, y, u):
    d.ellipse([x - 70 * u, y - 70 * u, x + 70 * u, y + 70 * u], fill=TILE, outline=ORANGE, width=int(8 * u))
    d.line([x, y - 34 * u, x, y + 34 * u], fill=PAPER, width=int(6 * u))
    d.line([x - 22 * u, y + 34 * u, x + 22 * u, y + 34 * u], fill=PAPER, width=int(6 * u))
    d.line([x - 38 * u, y - 24 * u, x + 38 * u, y - 24 * u], fill=PAPER, width=int(6 * u))
    for sx in (-38, 38):
        d.line([x + sx * u, y - 24 * u, x + sx * u, y + 2 * u], fill=MUTED, width=int(3 * u))
        d.chord([x + (sx - 18) * u, y - 8 * u, x + (sx + 18) * u, y + 16 * u], 0, 180, fill=PAPER)


def book(d, x, y, u):
    d.ellipse([x - 70 * u, y - 70 * u, x + 70 * u, y + 70 * u], fill=TILE, outline=GREEN, width=int(8 * u))
    for side in (-1, 1):
        pts = [(x, y - 22 * u), (x + side * 40 * u, y - 30 * u), (x + side * 40 * u, y + 26 * u), (x, y + 32 * u)]
        d.polygon(pts, fill=PAPER)
        for k in range(3):
            yy = y - 12 * u + k * 13 * u
            d.line([x + side * 8 * u, yy, x + side * 32 * u, yy - 3 * u], fill=MUTED, width=int(3 * u))
    d.line([x, y - 22 * u, x, y + 32 * u], fill=MUTED, width=int(3 * u))


def chip(d, x, y, u):
    s = 58 * u
    for k in range(7):
        off = (-s * 0.8) + k * (s * 1.6 / 6)
        for a, b in ((x + off, y - s), (x + off, y + s)):
            d.line([a, b - 16 * u, a, b + 16 * u], fill=GOLD, width=int(6 * u))
        for a, b in ((x - s, y + off), (x + s, y + off)):
            d.line([a - 16 * u, b, a + 16 * u, b], fill=GOLD, width=int(6 * u))
    d.rounded_rectangle([x - s, y - s, x + s, y + s], radius=10 * u, fill=CHIP)
    d.rounded_rectangle([x - s * 0.55, y - s * 0.55, x + s * 0.55, y + s * 0.55], radius=6 * u, fill=TILE, outline=MUTED, width=int(3 * u))


def scene(w, h):
    img = Image.new("RGB", (w * S, h * S), SURFACE)
    d = ImageDraw.Draw(img)
    u = h * S / 578
    cx, cy = w * S // 2, h * S // 2
    r = 190 * u
    # researcher -> judge -> builder on the outer track; judge -> researcher (fail) on an inner one
    for a0, a1 in ((-90 + 24, 30 - 32), (30 + 24, 150 - 32)):
        arrow_arc(d, cx, cy, r, a0, a1, MUTED, int(7 * u))
    arrow_arc(d, cx, cy, r * 0.72, -62, 12, ORANGE, int(6 * u), back=True)
    chip(d, cx, cy, u)
    for ang, draw in ((-90, magnifier), (30, scales), (150, book)):
        t = math.radians(ang)
        draw(d, cx + r * math.cos(t), cy + r * math.sin(t), u)
    return img.resize((w, h), Image.LANCZOS)


def save(img, stem):
    tmp = OUT / f"{stem}.jpg"
    img.save(tmp, quality=90)
    h = hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]
    final = OUT / f"{stem}.{h}.jpg"
    tmp.rename(final)
    print("wrote", final.name, img.size)


if __name__ == "__main__":
    save(scene(1376, 578), "devto-cover")
    save(scene(1200, 675), "builder-cover")
