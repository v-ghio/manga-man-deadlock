"""Paint the giant mango backpack (mango_pack_geom.py): a mango gone "passada" (bruised brown patches and white mould,
the friend's rotten tree joke) with a "7K · MANGA MAN" fruit-shop sticker, mango leaves, the woody stalk and the
sisal rope, each in its patch of the 2048 x 2048 backpack texture. Also plain material maps for the backpack
material: flat normals, light ambient occlusion and no glow, as the old maps belong to the log that is gone.

Everything is procedural except the sticker, which is drawn once into assets/mango_pack_sticker_7k.png (make_sticker
redraws it, given a heavy font such as Inter Black).
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
import mango_pack_geom as mg

STICKER_PNG = os.path.join(config.ASSETS_DIR, "mango_pack_sticker_7k.png")
STICKER_WIDTH_M = 0.3  # sticker width on the fruit, metres
STICKER_S = 0.55  # where along the fruit the sticker sits (0 = stalk end, 1 = tip)
ROTTEN = 0.8  # 0 = ripe, 1 = very rotten ("passada")
SKIN_SEED = 21
BLUSH_TURN = 0.11  # the red blush is centred this far around (in turns) from the side that faces the camera
SCREEN_R, SCREEN_U = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])  # back view: the sticker reads upright

ROUGHNESS = {"skin": 200, "rot": 240, "leaf": 170, "stalk": 230, "rope": 235}  # normal map alpha per patch


# ---- colours and noise -----------------------------------------------------------------------------------
def C(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def ss(e0, e1, x):
    t = np.clip((np.asarray(x, np.float32) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, np.float32)
    if t.ndim == 1:
        t = t[:, None]
    return a * (1 - t) + b * t


def _hash(ix, iy, iz, seed):
    n = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761 + 1013904223)
    n = (n ^ (n >> 13)) * 1274126177
    n = n ^ (n >> 16)
    return (n & 0xFFFF).astype(np.float32) / 65535.0


def vnoise(p, freq, seed=0):
    """Smooth 3D value noise in [0, 1]."""
    q = np.asarray(p, np.float64) * freq
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * _hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out.astype(np.float32)


def fbm(p, freq, seed=0, octaves=3):
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * vnoise(p, freq * 2 ** o, seed + 17 * o)
        norm += amp
        amp *= 0.5
    return tot / norm


def dots(p, freq, seed, density, size=0.35):
    """Sparse round dots (lenticels, specks): about `density` of the cells of a 3D lattice hold one."""
    q = np.asarray(p, np.float64) * freq
    i = np.floor(q).astype(np.int64)
    best = np.full(len(q), 9.0)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i + np.array([dx, dy, dz])
                on = _hash(c[:, 0], c[:, 1], c[:, 2], seed) < density
                jit = np.stack([_hash(c[:, 0], c[:, 1], c[:, 2], seed + k) for k in (1, 2, 3)], 1)
                d = np.linalg.norm(q - (c + 0.2 + 0.6 * jit), axis=1)
                best = np.where(on, np.minimum(best, d), best)
    return (1 - ss(size * 0.6, size, best)).astype(np.float32)


def _patch_grid(rect, pad=mg.PAD):
    """Pixel box (x0, y0, x1, y1) of a patch with its margin, and the patch-local (fu, fv) of every pixel there:
    0..1 inside the patch, a bit beyond in the margin."""
    x, y, w, h = rect
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(mg.TEX_SIZE, x + w + pad), min(mg.TEX_SIZE, y + h + pad)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    return (x0, y0, x1, y1), (xx - x) / (w - 1), (yy - y) / (h - 1)


def _rows(n, step=128):
    for a in range(0, n, step):
        yield slice(a, min(n, a + step))


# ---- mango skin ------------------------------------------------------------------------------------------
def skin_colour(u, v, seed=SKIN_SEED, blush_at=0.25, ripe=1.0, rotten=ROTTEN):
    """Mango skin at (u around, in turns; v from the stalk end 0 to the tip 1), RGB 0..1, and how rotten each
    point is (0..1). The blush is centred at u = blush_at."""
    v = np.clip(v, 0.0, 1.0)
    a = u * 2 * math.pi
    p3 = np.stack([np.cos(a) * 0.3, v * 1.2, np.sin(a) * 0.3], 1)
    n1 = fbm(p3, 3.0, seed)
    n2 = fbm(p3, 12.0, seed + 1)
    side = np.cos(a - blush_at * 2 * math.pi)
    green, lime, red, deep = C(96, 138, 44), C(168, 178, 58), C(222, 62, 44), C(170, 36, 40)
    yellow, orange = C(248, 204, 64), C(250, 152, 40)
    col = mix(yellow, orange, ss(0.25, 0.95, v * 0.75 + 0.35 * n1))
    blush = ss(-0.15, 0.75, side + 0.5 * (n1 - 0.5)) * ss(0.05, 0.3, v) * (0.75 + 0.25 * ripe)
    col = mix(col, red, blush * 0.9)
    col = mix(col, deep, ss(0.55, 0.95, side + 0.3 * (n2 - 0.5)) * blush * 0.45)
    shoulder = ss(0.32, 0.02, v + 0.12 * (n1 - 0.5)) * (1.2 - ripe)
    col = mix(col, lime, shoulder * 0.8)
    col = mix(col, green, ss(0.12, 0.0, v + 0.05 * (n2 - 0.5)) * 0.9)
    col = col * (0.94 + 0.1 * fbm(p3, 40.0, seed + 2, 2))[:, None]
    lent = dots(p3, 55.0, seed + 3, 0.35, 0.3)  # lenticels
    col = mix(col, C(255, 236, 170), lent * 0.5 * (0.4 + 0.6 * blush))
    fr = dots(p3, 20.0, seed + 4, 0.06, 0.32)  # small brown freckles
    col = mix(col, C(120, 70, 30), fr * 0.35)
    col = mix(col, C(70, 80, 30), ss(0.03, 0.0, v) * 0.8)  # dark dimple at the stalk
    rot = np.zeros(len(u), np.float32)
    if rotten > 0:
        rn = fbm(p3, 2.6, seed + 11)
        rn2 = fbm(p3, 9.0, seed + 12)
        bruise = ss(0.56, 0.66, rn + 0.15 * (rn2 - 0.5)) * rotten
        bc = mix(C(126, 80, 38), C(62, 40, 24), ss(0.6, 0.78, rn))
        bc = mix(bc, C(40, 26, 16), dots(p3, 70.0, seed + 13, 0.3, 0.4) * 0.7)
        col = mix(col, bc, bruise * 0.95)
        halo = ss(0.48, 0.58, rn) * (1 - bruise) * rotten
        col = mix(col, col * np.array([0.82, 0.72, 0.6], np.float32), halo * 0.7)
        fz = fbm(p3, 90.0, seed + 14, 2)
        mold = np.clip(ss(0.66, 0.74, rn + 0.12 * (rn2 - 0.5)) * ss(0.35, 0.7, fz + 0.2) * rotten, 0, 1)
        col = mix(col, mix(C(214, 214, 202), C(244, 244, 238), fz), mold)
        rot = np.clip(np.maximum(bruise, mold), 0, 1)
    return np.clip(col, 0, 1), rot


def make_sticker(font_path: str, text="7K", small="MANGA MAN", px=640) -> np.ndarray:
    """A fruit-shop sticker (RGBA, 0..1): white oval, green rim, orange inner line, big '7K', small brand line."""
    w, h = px, int(px * 0.66)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((4, 4, w - 4, h - 4), fill=(250, 246, 236, 255), outline=(40, 120, 60, 255), width=int(px * 0.035))
    inset = int(px * 0.06)
    d.ellipse((inset, inset, w - inset, h - inset), outline=(236, 120, 30, 255), width=int(px * 0.012))
    f1 = ImageFont.truetype(font_path, int(h * 0.5))
    b = d.textbbox((0, 0), text, font=f1)
    d.text(((w - (b[2] - b[0])) / 2 - b[0], h * 0.16 - b[1]), text, font=f1, fill=(28, 28, 28, 255))
    f2 = ImageFont.truetype(font_path, int(h * 0.12))
    b2 = d.textbbox((0, 0), small, font=f2)
    d.text(((w - (b2[2] - b2[0])) / 2 - b2[0], h * 0.72 - b2[1]), small, font=f2, fill=(40, 120, 60, 255))
    return np.asarray(im).astype(np.float32) / 255.0


def load_sticker() -> np.ndarray:
    return np.asarray(Image.open(STICKER_PNG).convert("RGBA")).astype(np.float32) / 255.0


def apply_decal(col, u, v, fruit: mg.Fruit, decal, s0, ph0, width_m):
    """Lay an RGBA decal (0..1) on skin colours `col` at (u, v), centred at (s0, ph0), upright as seen from behind.
    Returns the new colours and the decal's coverage."""
    dh, dw = decal.shape[:2]
    height_m = width_m * dh / dw
    n = np.cos(ph0) * fruit.b + np.sin(ph0) * fruit.c
    t_al = fruit.a
    t_ar = -math.sin(ph0) * fruit.b + math.cos(ph0) * fruit.c
    sr = mg._n(SCREEN_R - n * np.dot(SCREEN_R, n))
    su = mg._n(SCREEN_U - n * np.dot(SCREEN_U, n) - sr * np.dot(SCREEN_U, sr))
    circ = 2 * math.pi * float(fruit.R(s0)) * (1 + fruit.flat) / 2 * 1.03
    du = (u - ph0 / (2 * math.pi) + 0.5) % 1.0 - 0.5
    dv = v - s0
    w = (du * circ)[..., None] * t_ar + (dv * fruit.L)[..., None] * t_al
    mx_ = ((w @ sr / width_m + 0.5) * (dw - 1)).astype(np.float32)
    my_ = ((0.5 - w @ su / height_m) * (dh - 1)).astype(np.float32)
    rgba = np.stack([cv2.remap(np.ascontiguousarray(decal[..., k]), mx_, my_, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) for k in range(4)], -1)
    a = rgba[..., 3:4]
    return col * (1 - a) + rgba[..., :3] * a, a[..., 0]


def paint_skin(tex, rough, ao, fruit: mg.Fruit, sticker=None):
    """The fruit's patch: rotten mango skin, the sticker, rope shadows in the AO."""
    (x0, y0, x1, y1), fu, fv = _patch_grid(mg.SKIN_RECT)
    ph_cam = fruit.facing(mg.STICKER_VIEW)
    blush_at = ph_cam / (2 * math.pi) + BLUSH_TURN
    out = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    rot = np.zeros((y1 - y0, x1 - x0), np.float32)
    for r in _rows(y1 - y0):
        c, k = skin_colour(fu[r].ravel(), fv[r].ravel(), blush_at=blush_at)
        out[r] = c.reshape(-1, x1 - x0, 3)
        rot[r] = k.reshape(-1, x1 - x0)
    cover = np.zeros_like(rot)
    if sticker is not None:
        out, cover = apply_decal(out, fu, np.clip(fv, 0, 1), fruit, sticker, STICKER_S, ph_cam, STICKER_WIDTH_M)
    tex[y0:y1, x0:x1] = out
    rr = ROUGHNESS["skin"] + (ROUGHNESS["rot"] - ROUGHNESS["skin"]) * rot
    rough[y0:y1, x0:x1] = rr * (1 - cover) + 150 * cover  # the sticker is glossy paper
    sh = np.zeros_like(rot)
    v = np.clip(fv, 0, 1)
    for s0 in mg.BAND_SPOTS:
        sh = np.maximum(sh, np.exp(-((v - s0) / 0.012) ** 2))
    sh = np.maximum(sh, 0.6 * ss(0.05, 0.0, v))  # under the stalk
    ao[y0:y1, x0:x1] = 1.0 - 0.32 * sh


# ---- leaves, stalk, rope ---------------------------------------------------------------------------------
def leaf_colour(u, v, seed=5, old=0.0):
    """Mango leaf at (u across 0..1 with the midrib at 0.5, v from the base 0 to the tip 1), RGB 0..1."""
    p3 = np.stack([u * 0.05, v * 0.2, np.zeros(u.size)], 1)
    n = fbm(p3, 30.0, seed)
    c = np.abs(u - 0.5) * 2
    col = mix(np.broadcast_to(C(38, 84, 36), (u.size, 3)), C(64, 120, 50), ss(0.25, 0.8, n) * (1 - 0.5 * c))
    vein = np.abs(np.mod(v * 14 - c * 1.1, 1.0) - 0.5) * 2
    vl = (1 - ss(0.0, 0.1, np.abs(vein - 1))) * ss(0.08, 0.2, c) * (1 - ss(0.8, 0.95, c))
    col = mix(col, C(110, 150, 70), vl * 0.55)
    col = mix(col, C(186, 196, 116), (1 - ss(0.015, 0.05, np.abs(u - 0.5))) * 0.9)
    col = mix(col, C(26, 58, 26), ss(0.82, 1.0, c) * 0.7)
    if old > 0:
        sp = dots(p3, 90.0, seed + 3, 0.25, 0.4)
        col = mix(col, C(122, 92, 40), sp * old)
        col = mix(col, C(140, 104, 50), ss(0.86, 1.0, v + 0.05 * n) * old)
    return np.clip(col, 0, 1)


def paint_leaves(tex, rough):
    for k, (rect, seed, old) in enumerate(((mg.LEAF_RECTS[0], 5, 0.0), (mg.LEAF_RECTS[1], 6, 0.35))):
        (x0, y0, x1, y1), fu, fv = _patch_grid(rect)
        col = leaf_colour(np.clip(fv, 0, 1).ravel(), np.clip(fu, 0, 1).ravel(), seed, old)  # along -> x, across -> y
        tex[y0:y1, x0:x1] = col.reshape(y1 - y0, x1 - x0, 3)
        rough[y0:y1, x0:x1] = ROUGHNESS["leaf"]


def paint_stalk(tex, rough):
    """Woody, drying stalk: olive brown with fibres along it, darker and shrivelled where it meets the fruit."""
    (x0, y0, x1, y1), fu, fv = _patch_grid(mg.STALK_RECT)
    a = fu.ravel() * 2 * math.pi
    along = np.clip(fv, 0, 1).ravel()
    p3 = np.stack([np.cos(a) * 0.03, np.sin(a) * 0.03, along * 0.17], 1)
    fib = fbm(p3 * np.array([1.0, 1.0, 0.15]), 90.0, 31)
    n = fbm(p3, 30.0, 32)
    col = mix(C(84, 74, 40), C(118, 104, 58), ss(0.3, 0.75, fib))
    col = mix(col, C(58, 46, 28), ss(0.55, 0.8, n) * 0.6)
    col = mix(col, C(46, 36, 22), ss(0.2, 0.0, along) * 0.7)
    col = col * (0.9 + 0.2 * fbm(p3, 160.0, 33, 2))[:, None]
    tex[y0:y1, x0:x1] = np.clip(col, 0, 1).reshape(y1 - y0, x1 - x0, 3)
    rough[y0:y1, x0:x1] = ROUGHNESS["stalk"]
    # the cut end: light wood with a dark rim and a few growth rings
    (x0, y0, x1, y1), fu, fv = _patch_grid(mg.CAP_RECT)
    r = np.hypot(fu - 0.5, fv - 0.5).ravel() * 2
    p3 = np.stack([fu.ravel() * 0.05, fv.ravel() * 0.05, np.zeros(r.size)], 1)
    ring = 0.5 + 0.5 * np.sin(r * 22 + 2 * fbm(p3, 60.0, 34))
    col = mix(C(176, 150, 96), C(140, 112, 66), ring * 0.5)
    col = mix(col, C(70, 56, 30), ss(0.75, 0.95, r))
    tex[y0:y1, x0:x1] = np.clip(col, 0, 1).reshape(y1 - y0, x1 - x0, 3)
    rough[y0:y1, x0:x1] = ROUGHNESS["stalk"]


def paint_rope(tex, rough, ao):
    """Twisted sisal rope: diagonal strands with dark grooves; the loop's length is along x."""
    (x0, y0, x1, y1), fu, fv = _patch_grid(mg.ROPE_RECT)
    along = fu.ravel() * 2.0  # metres: a loop is about 2 m around
    across = (fv.ravel() % 1.0) * 2 * math.pi * mg.BAND_RADIUS
    p3 = np.stack([across, along * 0.25, np.zeros(along.size)], 1)
    s = np.mod((along + across * 1.5) / 0.012, 1.0)
    prof = np.sin(s * math.pi) ** 0.6
    col = mix(C(120, 90, 54), C(190, 154, 100), prof)
    col = col * (0.85 + 0.3 * fbm(p3, 220.0, 9, 2))[:, None]
    # the side pressed against the fruit is in shadow and a bit grubby
    inner = np.cos(fv.ravel() * 2 * math.pi)
    col = mix(col, C(96, 78, 50), ss(0.2, 1.0, -inner) * 0.25)
    tex[y0:y1, x0:x1] = np.clip(col, 0, 1).reshape(y1 - y0, x1 - x0, 3)
    rough[y0:y1, x0:x1] = ROUGHNESS["rope"]
    ao[y0:y1, x0:x1] = 1.0 - 0.18 * (1 - prof.reshape(y1 - y0, x1 - x0))  # darker in the grooves


# ---- the whole texture -----------------------------------------------------------------------------------
def build_maps(sticker=None):
    """Colour (RGBA uint8, metalness 0 in alpha), normal + roughness (RGBA uint8), AO (L uint8) and the glow mask
    (L uint8, all black) for the backpack material, 2048 x 2048."""
    S = mg.TEX_SIZE
    fruit = mg.Fruit()
    tex = np.empty((S, S, 3), np.float32)
    tex[:] = C(214, 120, 44)  # unused space: a mid mango orange, so blurred mips do not get dark edges
    rough = np.full((S, S), ROUGHNESS["skin"], np.float32)
    ao = np.ones((S, S), np.float32)
    paint_skin(tex, rough, ao, fruit, sticker if sticker is not None else load_sticker())
    paint_leaves(tex, rough)
    paint_stalk(tex, rough)
    paint_rope(tex, rough, ao)
    colour = np.dstack([np.clip(tex * 255.0, 0, 255), np.zeros((S, S))]).astype(np.uint8)
    normal = np.dstack([np.full((S, S), 128), np.full((S, S), 128), np.full((S, S), 255), np.clip(rough, 0, 255)]).astype(np.uint8)
    ao8 = np.clip(ao * 250.0, 0, 255).astype(np.uint8)
    glow = np.zeros((S, S), np.uint8)
    return colour, normal, ao8, glow
