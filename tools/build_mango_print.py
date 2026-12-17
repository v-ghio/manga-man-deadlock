"""Mango drawing kit, and the seamless all-mango print it was made for.

mango_tree_art.py draws the mangoes of the outfit's rotten mango tree with draw_whole_mango / render_sprite from
here. The print itself is no longer on the outfit, but it can still be drawn:

    python tools/build_mango_print.py              # writes assets/outfit_mango_print.png
    python tools/build_mango_print.py --preview    # also writes a 2x2 preview on green
    python tools/build_mango_print.py --leaves 0   # no little leaf on any mango

The print is all mango: whole mangoes (Tommy, Palmer, Rosa, Espada and yellow varieties), mangoes cut in half
showing the seed (caroco), hedgehog-cut cheeks (manga em cubinhos), slices and juice drops. Every motif is lit from
the top-left after it is rotated, so the light stays consistent across the tile. Output: 2048x2048 RGBA, straight
alpha, tiles seamlessly; a fixed seed and only numpy / opencv / pillow, so it can be regenerated exactly.
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

TILE = 2048
SS = 2  # motifs are drawn at 2x and downsampled
OUTLINE = 4.0  # outline width in tile pixels
OUT_PATH = os.path.join(config.ASSETS_DIR, "outfit_mango_print.png")
PREVIEW_PATH = os.path.join(config.PREV_DIR, "mango_print_preview.png")
PREVIEW_GREEN = (42, 118, 32)

LIGHT = np.array([-0.45, -0.62, 0.64], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)
HALF_VEC = LIGHT + np.array([0.0, 0.0, 1.0], dtype=np.float32)
HALF_VEC /= np.linalg.norm(HALF_VEC)
SPEC_COLOR = np.array([1.0, 0.97, 0.86], dtype=np.float32)
SHADOW_TINT = np.array([1.08, 0.86, 0.74], dtype=np.float32)  # shadows turn warm orange, not olive

SHADOW_OFFSET = (7, 10)  # px (x, y), away from the top-left light
SHADOW_BLUR = 6.0
SHADOW_ALPHA = 0.32


def rgb(*v: float) -> np.ndarray:
    return np.array(v, dtype=np.float32)


# (yellow, orange, blush, green, blush amount, green amount)
VARIETIES = [
    (rgb(1.00, 0.76, 0.18), rgb(0.99, 0.50, 0.09), rgb(0.86, 0.17, 0.13), rgb(0.55, 0.66, 0.15), 0.85, 0.30),  # Tommy
    (rgb(1.00, 0.72, 0.20), rgb(0.98, 0.47, 0.12), rgb(0.70, 0.12, 0.26), rgb(0.48, 0.60, 0.16), 0.95, 0.22),  # Palmer
    (rgb(1.00, 0.80, 0.24), rgb(1.00, 0.58, 0.14), rgb(0.94, 0.30, 0.26), rgb(0.62, 0.70, 0.18), 0.70, 0.12),  # Rosa
    (rgb(1.00, 0.83, 0.12), rgb(1.00, 0.64, 0.05), rgb(0.98, 0.44, 0.08), rgb(0.64, 0.72, 0.14), 0.30, 0.10),  # amarela
    (rgb(0.99, 0.78, 0.16), rgb(0.98, 0.56, 0.08), rgb(0.88, 0.26, 0.10), rgb(0.50, 0.66, 0.14), 0.45, 0.45),  # Espada
]
VARIETY_WEIGHTS = np.array([0.30, 0.24, 0.20, 0.10, 0.16])  # mostly red-blushed mangoes
FRUIT_LINE = rgb(0.30, 0.09, 0.04)
LENTICEL = rgb(1.00, 0.93, 0.62)
STEM = rgb(0.45, 0.28, 0.12)
STEM_LINE = rgb(0.20, 0.11, 0.04)
LEAF_DARK = rgb(0.10, 0.40, 0.16)
LEAF_LIGHT = rgb(0.22, 0.58, 0.22)
LEAF_RIB = rgb(0.62, 0.80, 0.38)
LEAF_LINE = rgb(0.04, 0.19, 0.07)
FLESH_LIGHT = rgb(1.00, 0.84, 0.32)
FLESH_DEEP = rgb(1.00, 0.60, 0.07)
FLESH_GAP = rgb(0.76, 0.33, 0.05)
SEED = rgb(0.94, 0.85, 0.60)
SEED_FIBER = rgb(0.80, 0.65, 0.38)
SEED_LINE = rgb(0.55, 0.37, 0.15)
JUICE = rgb(1.00, 0.64, 0.06)
JUICE_LIGHT = rgb(1.00, 0.84, 0.30)
JUICE_LINE = rgb(0.58, 0.27, 0.02)


# ----------------------------------------------------------------------------- helpers


def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    t = np.asarray(t, dtype=np.float32)
    return a + (b - a) * t[..., None]


def value_noise(size: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.random((cells, cells)).astype(np.float32)
    n = cv2.resize(g, (size, size), interpolation=cv2.INTER_CUBIC)
    n -= n.min()
    return n / max(float(n.max()), 1e-6)


def _fixed(pts: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(pts) * 16.0).astype(np.int32).reshape(-1, 1, 2)


def fill_poly(size: int, pts: np.ndarray) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [_fixed(pts)], 255, lineType=cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255.0


def stroke_poly(size: int, pts: np.ndarray, width: float, closed: bool = True) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.polylines(m, [_fixed(pts)], closed, 255, thickness=max(1, int(round(width))), lineType=cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255.0


def line_mask(size: int, pts: np.ndarray, width: float) -> np.ndarray:
    return stroke_poly(size, pts, width, closed=False)


def inside_distance(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((mask > 0.5).astype(np.uint8), cv2.DIST_L2, 5)


def dome(mask: np.ndarray, radius: float, blur: float) -> np.ndarray:
    """Rounded height field (0 at the silhouette, 1 on the ridge)."""
    t = np.clip(inside_distance(mask) / max(radius, 1e-3), 0.0, 1.0)
    h = np.sqrt(np.clip(1.0 - (1.0 - t) ** 2, 0.0, 1.0))
    if blur > 0:
        h = cv2.GaussianBlur(h, (0, 0), blur)
    return h * mask


def canvas_for(radius: float) -> tuple[int, float]:
    size = int(math.ceil(radius * SS)) * 2
    size += (-size) % (2 * SS)
    return size, size / 2.0


def rotate_pts(pts: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return pts @ np.array([[c, s], [-s, c]], dtype=np.float32)


class Layer:
    """One lit part of a motif: premultiplied albedo + height + gloss, drawn at SS resolution."""

    def __init__(self, size: int):
        self.rgba = np.zeros((size, size, 4), np.float32)
        self.height = np.zeros((size, size), np.float32)
        self.gloss = np.zeros((size, size), np.float32)
        self.zscale = 0.0
        self.spec_pow = 32.0

    def paint(self, color, alpha: np.ndarray) -> None:
        a = alpha[..., None]
        self.rgba[..., :3] = np.asarray(color, np.float32) * a + self.rgba[..., :3] * (1.0 - a)
        self.rgba[..., 3] = alpha + self.rgba[..., 3] * (1.0 - alpha)


def shade(rgb_premul: np.ndarray, alpha: np.ndarray, height: np.ndarray, gloss: np.ndarray, zscale: float, spec_pow: float) -> np.ndarray:
    hz = cv2.GaussianBlur(height, (0, 0), 1.2) * zscale
    gy, gx = np.gradient(hz)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    nx, ny, nz = -gx * inv, -gy * inv, inv
    ndl = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0.0, 1.0)
    # Soft lambert plus a gentle cel band; a flat surface keeps its albedo (factor ~1.0)
    lit = 0.56 + 0.56 * (0.55 * ndl + 0.45 * smoothstep(0.28, 0.60, ndl))
    dark = np.clip((1.0 - lit) / 0.44, 0.0, 1.0)[..., None]
    factor = lit[..., None] * (1.0 + (SHADOW_TINT - 1.0) * dark)
    ndh = np.clip(nx * HALF_VEC[0] + ny * HALF_VEC[1] + nz * HALF_VEC[2], 0.0, 1.0)
    spec = (ndh ** spec_pow) * gloss
    return rgb_premul * factor + (spec * alpha)[..., None] * SPEC_COLOR


def render_sprite(layers: list[Layer], size: int, angle_deg: float) -> np.ndarray:
    """Rotate every layer, light it in tile orientation, stack, and downsample to tile pixels."""
    c = size / 2.0
    m = cv2.getRotationMatrix2D((c, c), angle_deg, 1.0)

    def warp(img):
        return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    out = np.zeros((size, size, 4), np.float32)
    for layer in layers:
        rgba = warp(layer.rgba)
        a = np.clip(rgba[..., 3], 0.0, 1.0)
        col = rgba[..., :3]
        if layer.zscale > 0:
            col = shade(col, a, warp(layer.height), warp(layer.gloss), layer.zscale, layer.spec_pow)
        out[..., :3] = col + out[..., :3] * (1.0 - a[..., None])
        out[..., 3] = a + out[..., 3] * (1.0 - a)
    return cv2.resize(out, (size // SS, size // SS), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- shapes


def mango_outline(length: float, width: float, bend: float, beak: float, taper: float, n: int = 720) -> np.ndarray:
    """Kidney-shaped mango silhouette, stem end up, centred on (0, 0), in pixels."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    v = -np.cos(t)  # -1 at the stem (top), +1 at the tip (bottom)
    p = 0.82 + 0.50 * ((v + 1.0) / 2.0) ** 2  # full shoulders, narrower tip
    s = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** p
    x = 0.5 * width * s * (1.0 + taper * (-v))
    x += bend * 0.5 * width * v ** 2  # kidney curve
    x += beak * 0.5 * width * np.clip(v, 0.0, 1.0) ** 4  # little hooked "nariz" at the tip
    y = 0.5 * length * v
    x -= 0.5 * (x.max() + x.min())
    return np.stack([x, y], axis=1).astype(np.float32)


def pick_variety(rng):
    return VARIETIES[rng.choice(len(VARIETIES), p=VARIETY_WEIGHTS / VARIETY_WEIGHTS.sum())]


def skin_colors(rng, size, variety, vx, vy, side):
    yellow, orange, blush, green, blush_amt, green_amt = variety
    n1 = value_noise(size, 4, rng)
    n2 = value_noise(size, 9, rng)
    col = mix(yellow, orange, np.clip(0.38 + 0.6 * (n2 - 0.5) + 0.22 * vy, 0.0, 1.0))
    w_g = green_amt * smoothstep(0.2, 1.0, 0.7 * vy - 0.35 * side * vx + 0.7 * (n1 - 0.5))
    col = mix(col, green, w_g)
    w_r = blush_amt * smoothstep(0.0, 0.8, 0.6 * (-vy) + 0.45 * side * vx + 0.8 * (n1 - 0.5) + 0.15)
    return mix(col, blush, w_r), w_r


def lenticels(rng, size, region: np.ndarray, per_px: float) -> np.ndarray:
    ys, xs = np.nonzero(region)
    if len(ys) == 0:
        return np.zeros((size, size), np.float32)
    k = max(1, int(len(ys) / (SS * SS) * per_px))
    idx = rng.choice(len(ys), size=min(k, len(ys)), replace=False)
    dots = np.zeros((size, size), np.uint8)
    for i in idx:
        r = rng.uniform(0.7, 1.5) * SS
        cv2.circle(dots, (int(xs[i] * 4), int(ys[i] * 4)), int(r * 4), 255, -1, cv2.LINE_AA, shift=2)
    return dots.astype(np.float32) / 255.0


# ----------------------------------------------------------------------------- motifs


def draw_whole_mango(rng, length: float, leaf_chance: float):
    width = length * rng.uniform(0.62, 0.70)
    has_leaf = rng.random() < leaf_chance
    size, c = canvas_for(0.64 * length + (0.48 * length if has_leaf else 0.0) + 8)
    pts = mango_outline(length, width, rng.uniform(0.10, 0.22), rng.uniform(0.05, 0.14), rng.uniform(0.05, 0.11)) * SS + c
    body = fill_poly(size, pts)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    vx = (xx - c) / (0.5 * width * SS)
    vy = (yy - c) / (0.5 * length * SS)
    side = 1.0 if rng.random() < 0.5 else -1.0
    col, w_r = skin_colors(rng, size, pick_variety(rng), vx, vy, side)

    dots = lenticels(rng, size, inside_distance(body) > 3 * SS, 1.0 / 230.0)
    col = mix(col, LENTICEL, dots * (0.18 + 0.5 * w_r))

    top = pts[np.argmin(pts[:, 1])]
    cav = np.exp(-((xx - top[0]) ** 2 + (yy - top[1] - 0.045 * length * SS) ** 2) / (2.0 * (0.085 * width * SS) ** 2))
    col = col * (1.0 - 0.20 * cav)[..., None]

    fruit = Layer(size)
    fruit.paint(col, body)
    fruit.height = dome(body, 0.5 * width * SS, 0.05 * width * SS) * (1.0 - 0.18 * cav)
    fruit.gloss = body * 0.55
    fruit.zscale = 0.45 * width * SS
    fruit.spec_pow = 30.0
    fruit.paint(FRUIT_LINE, stroke_poly(size, pts, OUTLINE * SS))
    layers = [fruit]

    # Stem poking out of the shoulder
    lean = rng.uniform(-0.35, 0.35)
    base = top + np.array([0.0, 0.03 * length * SS], np.float32)
    tip = base + np.array([math.sin(lean), -math.cos(lean)], np.float32) * 0.085 * length * SS
    stem_pts = np.stack([base, 0.5 * (base + tip) + np.array([0.006 * length * SS * side, 0.0]), tip])
    stem_w = max(3.0, 0.075 * width) * SS
    stem = Layer(size)
    stem.paint(STEM_LINE, line_mask(size, stem_pts, stem_w + 2.0 * OUTLINE * SS))
    stem_in = line_mask(size, stem_pts, stem_w)
    stem.paint(STEM, stem_in)
    stem.height = dome(stem_in, 0.5 * stem_w, 1.0)
    stem.gloss = stem_in * 0.2
    stem.zscale = 0.5 * stem_w
    layers.append(stem)

    if has_leaf:
        ang = lean - side * rng.uniform(0.75, 1.20)
        leaf_len = rng.uniform(0.40, 0.50) * length
        leaf_w = leaf_len * rng.uniform(0.28, 0.33)
        curl = rng.choice([-1.0, 1.0]) * 0.10 * leaf_len
        s = np.linspace(0.0, 1.0, 160)
        half = 0.5 * leaf_w * np.sin(np.pi * s ** 0.8) ** 0.9
        mid = curl * s ** 2
        local = np.concatenate([np.stack([s * leaf_len, mid + half], 1), np.stack([s * leaf_len, mid - half], 1)[::-1]])
        direction = np.array([math.sin(ang), -math.cos(ang)], np.float32)
        normal = np.array([math.cos(ang), math.sin(ang)], np.float32)
        attach = tip - direction * 0.01 * length * SS
        to_px = lambda q: attach + (q[:, :1] * direction + q[:, 1:2] * normal) * SS
        leaf_pts = to_px(local)
        leaf_mask = fill_poly(size, leaf_pts)
        rel_s = ((xx - attach[0]) * direction[0] + (yy - attach[1]) * direction[1]) / SS
        rel_n = ((xx - attach[0]) * normal[0] + (yy - attach[1]) * normal[1]) / SS
        tone = smoothstep(-1.0, 1.0, rel_n - curl * np.clip(rel_s / leaf_len, 0, 1) ** 2)
        leaf = Layer(size)
        leaf.paint(mix(LEAF_DARK, LEAF_LIGHT, tone), leaf_mask)
        rib = to_px(np.stack([s[:140] * leaf_len, mid[:140]], 1))
        leaf.paint(LEAF_RIB, line_mask(size, rib, 1.4 * SS) * leaf_mask)
        leaf.paint(LEAF_LINE, stroke_poly(size, leaf_pts, 0.8 * OUTLINE * SS))
        leaf.height = dome(leaf_mask, 0.5 * leaf_w * SS, 2.0)
        leaf.gloss = leaf_mask * 0.35
        leaf.zscale = 0.25 * leaf_w * SS
        layers.append(leaf)
    return layers, size


def draw_half_mango(rng, length: float):
    """Mango cut lengthwise: skin rim, juicy flesh with fibres, and the flat seed (caroco)."""
    width = length * rng.uniform(0.64, 0.72)
    size, c = canvas_for(0.64 * length + 8)
    pts = mango_outline(length, width, rng.uniform(0.08, 0.16), rng.uniform(0.04, 0.10), rng.uniform(0.05, 0.10)) * SS + c
    body = fill_poly(size, pts)
    d = inside_distance(body)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    variety = pick_variety(rng)
    side = 1.0 if rng.random() < 0.5 else -1.0
    skin, _ = skin_colors(rng, size, variety, (xx - c) / (0.5 * width * SS), (yy - c) / (0.5 * length * SS), side)

    seed_c = np.array([c + 0.04 * width * SS * side, c + 0.02 * length * SS], np.float32)
    rr = np.sqrt(((xx - seed_c[0]) / (0.5 * width * SS)) ** 2 + ((yy - seed_c[1]) / (0.5 * length * SS)) ** 2)
    flesh = mix(FLESH_LIGHT, FLESH_DEEP, smoothstep(0.30, 1.05, rr))
    theta = np.arctan2(yy - seed_c[1], xx - seed_c[0])
    n1 = value_noise(size, 6, rng)
    fib = smoothstep(0.78, 1.0, 0.5 + 0.5 * np.sin(theta * 40.0 + 7.0 * n1)) * smoothstep(0.3, 0.6, rr) * 0.22
    flesh = mix(flesh, FLESH_LIGHT * 1.04, fib)
    rim = 0.05 * width * SS
    col = mix(flesh, skin, 1.0 - smoothstep(0.7 * rim, 1.15 * rim, d))

    half = Layer(size)
    half.paint(col, body)
    half.height = 0.35 * dome(body, 0.5 * width * SS, 0.05 * width * SS)
    half.gloss = body * smoothstep(1.2 * rim, 2.0 * rim, d) * 0.9
    half.zscale = 0.35 * width * SS
    half.spec_pow = 55.0
    half.paint(FRUIT_LINE, stroke_poly(size, pts, OUTLINE * SS))

    seed_pts = mango_outline(0.60 * length, 0.36 * width, 0.05, 0.0, 0.04) * SS + seed_c
    seed_mask = fill_poly(size, seed_pts)
    ang = rng.uniform(0.5, 0.9)
    stripes = 0.5 + 0.5 * np.sin(((xx - seed_c[0]) * math.cos(ang) + (yy - seed_c[1]) * math.sin(ang)) / SS * 0.55 + 5.0 * n1)
    seed_col = mix(SEED, SEED_FIBER, smoothstep(0.55, 0.95, stripes) * 0.6)
    seed = Layer(size)
    seed.paint(seed_col, seed_mask)
    seed.paint(SEED_LINE, stroke_poly(size, seed_pts, 0.8 * OUTLINE * SS))
    seed.height = dome(seed_mask, 0.18 * width * SS, 2.0)
    seed.gloss = seed_mask * 0.25
    seed.zscale = 0.10 * width * SS
    return [half, seed], size


def superellipse(half: float, ang: float, n: int = 64, power: float = 4.0) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = half * np.sign(c) * np.abs(c) ** (2.0 / power)
    y = half * np.sign(s) * np.abs(s) ** (2.0 / power)
    return rotate_pts(np.stack([x, y], 1).astype(np.float32), ang)


def draw_hedgehog(rng, length: float):
    """Mango cheek cut in a grid and turned inside out: manga em cubinhos."""
    width = length * rng.uniform(0.74, 0.82)
    size, c = canvas_for(0.62 * length + 8)
    pts = mango_outline(length, width, 0.06, 0.04, 0.05) * SS + c
    body = fill_poly(size, pts)
    d = inside_distance(body)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    variety = pick_variety(rng)
    skin, _ = skin_colors(rng, size, variety, (xx - c) / (0.5 * width * SS), (yy - c) / (0.5 * length * SS), 1.0)
    rim = 0.075 * width * SS

    base = Layer(size)
    base.paint(FLESH_GAP, body)
    base.paint(skin, body * (1.0 - smoothstep(0.75 * rim, 1.1 * rim, d)))
    base.height = dome(body, 0.5 * width * SS, 0.05 * width * SS)
    base.gloss = body * 0.3
    base.zscale = 0.25 * width * SS
    base.paint(FRUIT_LINE, stroke_poly(size, pts, OUTLINE * SS))

    spacing = width * SS / rng.uniform(3.6, 4.1)
    inner = d > rim + 0.05 * spacing
    cubes = np.zeros((size, size), np.uint8)
    lattice = rng.uniform(0.6, 0.95)
    for i in range(-9, 10):
        for j in range(-9, 10):
            p = rotate_pts(np.array([[i * spacing, j * spacing]], np.float32), lattice)[0] + c
            if not (0 <= p[0] < size and 0 <= p[1] < size) or not inner[int(p[1]), int(p[0])]:
                continue
            sq = superellipse(0.45 * spacing * rng.uniform(0.94, 1.03), lattice, power=4.0) + p
            cv2.fillPoly(cubes, [_fixed(sq)], 255, lineType=cv2.LINE_AA, shift=4)
    cube_mask = cubes.astype(np.float32) / 255.0 * smoothstep(0.9 * rim, 1.1 * rim, d)
    n1 = value_noise(size, 7, rng)
    flesh = mix(FLESH_DEEP, FLESH_LIGHT, np.clip(0.35 + 0.9 * (n1 - 0.5) + 0.25 * (1.0 - d / d.max()), 0.0, 1.0))
    top = Layer(size)
    top.paint(flesh, cube_mask)
    bevel = smoothstep(0.0, 0.26 * spacing, inside_distance(cube_mask))
    top.height = (0.55 * bevel + 0.45 * base.height) * cube_mask
    top.gloss = cube_mask * 0.75
    top.zscale = 0.45 * spacing
    top.spec_pow = 40.0
    return [base, top], size


def draw_slice(rng, length: float):
    """Chunky half-moon slice: juicy flesh on top of a red/orange/green skin band."""
    a = 0.5 * length
    b = rng.uniform(0.34, 0.40) * length
    b_in = b * rng.uniform(0.08, 0.18)
    size, c = canvas_for(0.56 * length + 8)
    th = np.linspace(0.0, np.pi, 180)
    shift = np.array([0.0, -0.5 * (b + b_in)], np.float32)
    outer = np.stack([a * np.cos(th), b * np.sin(th)], 1)
    inner = np.stack([a * np.cos(th), b_in * np.sin(th)], 1)[::-1]
    pts = (np.concatenate([outer, inner]) + shift) * SS + c
    body = fill_poly(size, pts)
    rim_w = 0.09 * length
    flesh_outer = np.stack([(a - 0.6 * rim_w) * np.cos(th), (b - rim_w) * np.sin(th)], 1)
    flesh_pts = (np.concatenate([flesh_outer, inner]) + shift) * SS + c
    flesh_mask = fill_poly(size, flesh_pts) * body
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    variety = pick_variety(rng)
    vx = (xx - c) / (a * SS)
    skin, _ = skin_colors(rng, size, variety, vx, np.full_like(vx, -0.6), 1.0)
    # Depth below the cut: 0 at the top edge, 1 at the skin
    ex = np.clip(1.0 - vx ** 2, 0.0, 1.0) ** 0.5
    y_rel = (yy - c) / SS - shift[1]
    depth = np.clip((y_rel - b_in * ex) / np.maximum((b - b_in) * ex, 1e-3), 0.0, 1.0)
    flesh = mix(FLESH_LIGHT, FLESH_DEEP, smoothstep(0.05, 1.0, depth))
    arcs = smoothstep(0.80, 1.0, 0.5 + 0.5 * np.sin(depth * 26.0 + 4.0 * value_noise(size, 5, rng)))
    flesh = mix(flesh, FLESH_LIGHT * 1.03, arcs * 0.18)
    sl = Layer(size)
    sl.paint(skin, body)
    sl.paint(flesh, flesh_mask)
    sl.height = dome(body, 0.30 * b * SS, 0.04 * length * SS)
    sl.gloss = flesh_mask * 0.8
    sl.zscale = 0.30 * b * SS
    sl.spec_pow = 45.0
    sl.paint(FRUIT_LINE, stroke_poly(size, pts, OUTLINE * SS))
    return [sl], size


def draw_drop(rng, length: float):
    """Drop of mango juice with a wet highlight."""
    size, c = canvas_for(0.62 * length + 6)
    t = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    x = 0.5 * length * 0.80 * np.sin(t) * np.abs(np.sin(t / 2.0)) ** 1.1
    y = -0.5 * length * np.cos(t)
    pts = np.stack([x, y - 0.08 * length], 1) * SS + c
    body = fill_poly(size, pts)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    col = mix(JUICE_LIGHT, JUICE, smoothstep(-0.5, 0.6, (yy - c) / (0.5 * length * SS)))
    drop = Layer(size)
    drop.paint(col, body)
    drop.height = dome(body, 0.32 * length * SS, 1.5)
    drop.gloss = body
    drop.zscale = 0.35 * length * SS
    drop.spec_pow = 60.0
    drop.paint(JUICE_LINE, stroke_poly(size, pts, 0.8 * OUTLINE * SS))
    return [drop], size


def draw_cube(rng, length: float):
    size, c = canvas_for(0.80 * length + 6)
    pts = superellipse(0.5 * length * SS, 0.0, power=5.0) + c
    body = fill_poly(size, pts)
    n1 = value_noise(size, 3, rng)
    cube = Layer(size)
    cube.paint(mix(FLESH_DEEP, FLESH_LIGHT, 0.35 + 0.4 * n1), body)
    cube.height = smoothstep(0.0, 0.28 * length * SS, inside_distance(body)) * body
    cube.gloss = body * 0.8
    cube.zscale = 0.30 * length * SS
    cube.spec_pow = 40.0
    cube.paint(FRUIT_LINE, stroke_poly(size, pts, 0.8 * OUTLINE * SS))
    return [cube], size


# ----------------------------------------------------------------------------- layout


def paste_wrap(tile: np.ndarray, spr: np.ndarray, x0: int, y0: int) -> None:
    t = tile.shape[0]
    rows = (np.arange(spr.shape[0]) + y0) % t
    cols = (np.arange(spr.shape[1]) + x0) % t
    ix = np.ix_(rows, cols)
    tile[ix] = spr + tile[ix] * (1.0 - spr[..., 3:4])


class Packer:
    """Toroidal non-overlap placement on a coarse occupancy grid."""

    def __init__(self, tile: int, cell: int = 4, margin: int = 14):
        self.cell = cell
        self.margin = margin
        self.grid = np.zeros((tile // cell, tile // cell), bool)

    def footprint(self, alpha: np.ndarray) -> np.ndarray:
        k = 2 * self.margin + 1
        fp = cv2.dilate((alpha > 0.04).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        h, w = fp.shape
        hc, wc = -(-h // self.cell), -(-w // self.cell)
        pad = np.zeros((hc * self.cell, wc * self.cell), np.uint8)
        pad[:h, :w] = fp
        return pad.reshape(hc, self.cell, wc, self.cell).max(axis=(1, 3)) > 0

    def try_place(self, rng, fp: np.ndarray, attempts: int = 600, candidates: int = 40):
        """Best-candidate placement: among free spots, take the one farthest from other motifs."""
        g = self.grid.shape[0]
        pad = g // 4
        occ = np.pad(self.grid, pad, mode="wrap")
        clearance = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5)[pad:-pad, pad:-pad]
        best, found = None, 0
        for _ in range(attempts):
            gx, gy = int(rng.integers(g)), int(rng.integers(g))
            ix = np.ix_((np.arange(fp.shape[0]) + gy) % g, (np.arange(fp.shape[1]) + gx) % g)
            if (self.grid[ix] & fp).any():
                continue
            score = clearance[(gy + fp.shape[0] // 2) % g, (gx + fp.shape[1] // 2) % g]
            if best is None or score > best[0]:
                best = (score, gx, gy, ix)
            found += 1
            if found >= candidates:
                break
        if best is None:
            return None
        _, gx, gy, ix = best
        self.grid[ix] |= fp
        return gx * self.cell, gy * self.cell


PLAN = [
    # kind, count, (min length, max length) in tile pixels
    ("whole", 16, (250, 320)),
    ("half", 4, (240, 290)),
    ("hedgehog", 3, (230, 270)),
    ("slice", 3, (180, 230)),
    ("drop", 7, (50, 72)),
    ("cube", 5, (42, 54)),
]


def build_print(seed: int, leaf_chance: float, plan=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    plan = plan or PLAN
    jobs = []
    for kind, count, (lo, hi) in plan:
        jobs += [(kind, lo, hi)] * count
    big = [j for j in jobs if j[0] in ("whole", "half", "hedgehog")]
    rng.shuffle(big)
    jobs = big + [j for j in jobs if j[0] not in ("whole", "half", "hedgehog")]

    tile = np.zeros((TILE, TILE, 4), np.float32)
    packer = Packer(TILE)
    placed = {}
    for kind, lo, hi in jobs:
        length = rng.uniform(lo, hi)
        if kind == "whole":
            layers, size = draw_whole_mango(rng, length, leaf_chance)
        elif kind == "half":
            layers, size = draw_half_mango(rng, length)
        elif kind == "hedgehog":
            layers, size = draw_hedgehog(rng, length)
        elif kind == "slice":
            layers, size = draw_slice(rng, length)
        elif kind == "drop":
            layers, size = draw_drop(rng, length)
        else:
            layers, size = draw_cube(rng, length)
        spr = render_sprite(layers, size, rng.uniform(0.0, 360.0))
        pos = packer.try_place(rng, packer.footprint(spr[..., 3]))
        if pos is None:
            continue
        paste_wrap(tile, spr, *pos)
        placed[kind] = placed.get(kind, 0) + 1
    print("Placed motifs:", placed)

    # Soft drop shadow under the motifs (wrapped so the tile stays seamless)
    pad = 48
    alpha = np.pad(tile[..., 3], pad, mode="wrap")
    sh = cv2.GaussianBlur(alpha, (0, 0), SHADOW_BLUR)[pad:-pad, pad:-pad]
    sh = np.roll(sh, SHADOW_OFFSET, axis=(1, 0)) * SHADOW_ALPHA
    tile[..., 3] = tile[..., 3] + sh * (1.0 - tile[..., 3])
    return tile


def to_straight_rgba(tile: np.ndarray) -> np.ndarray:
    a = np.clip(tile[..., 3], 0.0, 1.0)
    col = np.where(a[..., None] > 1e-4, tile[..., :3] / np.maximum(a[..., None], 1e-4), 0.0)
    return np.dstack([np.clip(col, 0.0, 1.0) * 255.0, a * 255.0]).round().astype(np.uint8)


def save_preview(rgba: np.ndarray, path: str) -> None:
    arr = rgba.astype(np.float32) / 255.0
    bg = np.array(PREVIEW_GREEN, np.float32) / 255.0
    comp = arr[..., :3] * arr[..., 3:4] + bg * (1.0 - arr[..., 3:4])
    half = cv2.resize(comp, (TILE // 2, TILE // 2), interpolation=cv2.INTER_AREA)
    tiled = np.tile(half, (2, 2, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((np.clip(tiled, 0, 1) * 255).astype(np.uint8)).save(path)
    print("Saved preview:", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--leaves", type=float, default=0.3, help="chance (0-1) that a whole mango gets a little leaf")
    ap.add_argument("--out", default=OUT_PATH)
    ap.add_argument("--preview", nargs="?", const=PREVIEW_PATH, default=None, help="also save a 2x2 preview on green")
    args = ap.parse_args()

    rgba = to_straight_rgba(build_print(args.seed, args.leaves))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(args.out, optimize=True)
    print("Saved mango print:", args.out)
    if args.preview:
        save_preview(rgba, args.preview)


if __name__ == "__main__":
    main()
