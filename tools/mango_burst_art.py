"""Procedural art for Skill 1's burst (the grenade): round juice drops, the juice crown that stands on the edge of
the area, the juice puddle that fills the whole area, and a thin juice film with drips for the burst bubble. Only
numpy / scipy here; the helpers (smoothstep, compositing, colour bleed) are the ones mango_beam_art.py uses.

Each painter returns straight-alpha RGBA floats in 0..1 (H, W, 4); mango_beam_art.to_image() turns that into a PIL
image with the colours bled under the transparent pixels, so the mip maps do not get dark fringes.

Run this file to write the textures and a contact sheet to work/textures/skill1_preview/.
"""

from __future__ import annotations

import math
import os

import numpy as np

import config
from mango_beam_art import contact_sheet, over, ss, to_image

JUICE = np.array([255, 150, 22], np.float32) / 255.0  # main juice orange
JUICE_LIGHT = np.array([255, 186, 40], np.float32) / 255.0  # thinner, lighter juice
JUICE_DEEP = np.array([190, 70, 6], np.float32) / 255.0  # deep edge / shadow
SHINE = np.array([255, 246, 220], np.float32) / 255.0  # wet highlight


# ---- noise ---------------------------------------------------------------------------------------------------
def _vnoise(x, y, seed=0, wrap_y=None):
    """Value noise on a unit grid. With wrap_y = n, the noise repeats every n cells in y (seamless tiles)."""
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    xf, yf = x - xi, y - yi
    xf, yf = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)

    def h(ix, iy):
        if wrap_y:
            iy = np.mod(iy, wrap_y)
        n = (ix * 73856093) ^ (iy * 19349663) ^ (seed * 83492791 + 12345)
        n = (n ^ (n >> 13)) * 1274126177
        return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float32) / 65535.0

    a, b, c, d = h(xi, yi), h(xi + 1, yi), h(xi, yi + 1), h(xi + 1, yi + 1)
    return (a * (1 - xf) + b * xf) * (1 - yf) + (c * (1 - xf) + d * xf) * yf


def fbm(x, y, seed=0, octaves=4, wrap_y=None):
    s, a, n = 0.0, 1.0, 0.0
    for o in range(octaves):
        k = 2 ** o
        s = s + a * _vnoise(x * k, y * k, seed + 31 * o, wrap_y * k if wrap_y else None)
        n += a
        a *= 0.5
    return s / n


def _grid(S):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    return (xx + 0.5) / S * 2 - 1, (yy + 0.5) / S * 2 - 1


# ---- 1. a juice drop (sprite) -----------------------------------------------------------------------------------
def juice_drop(S=512):
    """One round drop of mango juice, painted in its final colours (the particles keep their colour near white):
    a deeper orange rim, a lighter belly where light passes through, a sharp wet highlight up and left and a soft
    bounce light at the bottom. Fills about 86% of the sprite, so even small drops read as drops."""
    x, y = _grid(S)
    r = np.sqrt(x * x + y * y)
    a = ss(0.88, 0.84, r)
    body = np.clip(1 - r / 0.86, 0, 1)
    col = JUICE_DEEP[None, None] * (1 - ss(0.0, 0.55, body)[..., None]) + JUICE[None, None] * ss(0.0, 0.55, body)[..., None]
    glow = np.exp(-(((x - 0.12) / 0.42) ** 2 + ((y - 0.28) / 0.36) ** 2))  # light through the drop
    col = col * (1 - 0.6 * glow[..., None]) + JUICE_LIGHT[None, None] * 1.05 * 0.6 * glow[..., None]
    hl = np.exp(-(((x + 0.33) / 0.17) ** 2 + ((y + 0.36) / 0.12) ** 2))
    col = col * (1 - hl[..., None]) + SHINE[None, None] * hl[..., None]
    hl2 = np.exp(-(((x + 0.08) / 0.06) ** 2 + ((y + 0.52) / 0.05) ** 2)) * 0.8
    col = col * (1 - hl2[..., None]) + SHINE[None, None] * hl2[..., None]
    bounce = ss(0.55, 0.8, r) * ss(0.2, 0.75, y) * 0.35
    col = col * (1 - bounce[..., None]) + JUICE_LIGHT[None, None] * bounce[..., None]
    return np.dstack([np.clip(col, 0, 1), a]).astype(np.float32)


# ---- 2. the juice crown on the edge of the area (rope texture) ----------------------------------------------------
def juice_crown(S=512, seed=5, cusps=3):
    """Rope texture for the edge band (kelvin_ice_grenade_explode_wall_v2): U (x) runs across the band, V (y) along
    the ring, one tile between two neighbouring rope points, so the tile repeats in y.

    The band is drawn the same on both halves of U, because the rope's centre line is the ground: if the band
    stands up, only its upper half shows and reads as a crown of juice rising from the puddle's edge (a thin wall
    with a scalloped rim, tapered spikes and a drop flying off each one); if it lies flat, it reads as a splash
    ring with spikes and drops on both sides. Painted in the final colours."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = (xx + 0.5) / S
    v = (yy + 0.5) / S
    img = np.zeros((S, S, 4), np.float32)
    n_wall = fbm(u * 6, v * 4, seed, 3, wrap_y=4)
    for side, sgn in ((0, 1.0), (1, -1.0)):
        h = (u - 0.5) * sgn  # 0 on the ground line, 0.5 at this side's edge
        on = h >= -0.004
        # cusps: random but evenly spread positions along the tile, different on the two sides
        cy = (np.arange(cusps) + rng.uniform(-0.3, 0.3, cusps) + 0.5 * side) / cusps
        dv = np.min(np.stack([np.abs(((v - c + 0.5) % 1.0) - 0.5) for c in cy]), 0)  # tile distance to nearest cusp
        spacing = 1.0 / cusps
        wall_top = 0.14 + 0.035 * (1 - np.clip(dv / (spacing * 0.5), 0, 1)) ** 2 + 0.012 * (n_wall - 0.5)
        wall = ss(wall_top + 0.006, wall_top - 0.006, h) * on
        # the wall: deep orange at the ground, lighter and thinner towards its rim, a bright wet line under the rim
        t = np.clip(h / np.maximum(wall_top, 1e-3), 0, 1)
        col = JUICE_DEEP[None, None] * (1 - ss(-0.3, 0.45, t)[..., None]) + JUICE[None, None] * ss(-0.3, 0.45, t)[..., None]
        col = col * (1 - 0.5 * ss(0.55, 1.0, t)[..., None]) + JUICE_LIGHT[None, None] * 0.5 * ss(0.55, 1.0, t)[..., None]
        rim = np.exp(-((h - (wall_top - 0.018)) / 0.008) ** 2) * on
        col = col * (1 - 0.7 * rim[..., None]) + SHINE[None, None] * 0.7 * rim[..., None]
        streak = ss(0.62, 0.8, fbm(u * 3, v * 22, seed + 7, 2, wrap_y=22)) * (1 - t) * 0.35  # runs of thicker juice
        col = col * (1 - streak[..., None]) + JUICE_DEEP[None, None] * streak[..., None]
        a = wall * (0.82 + 0.18 * t)
        layer = np.dstack([col, a])
        # spikes rising from each cusp, a bead of juice on each tip and a drop flying off it
        for k, c in enumerate(cy):
            base = 0.12
            top = 0.165 + rng.uniform(0.045, 0.13)  # about 0.25-0.55 m above the wall's foot
            wid = rng.uniform(0.085, 0.13)  # fat at the foot, like a splash cusp, not a thin candle
            dvs = ((v - c + 0.5) % 1.0) - 0.5
            tt = np.clip((h - base) / (top - base), 0, 1)
            fillet = 0.03 * np.exp(-(tt / 0.16) ** 2)  # flares into the wall instead of standing on it
            half = wid * (1 - tt) ** 0.6 * 0.75 + 0.004 + fillet
            core = ss(half + 0.003, half - 0.003, np.abs(dvs)) * ss(base - 0.02, base + 0.02, h) * (h <= top)
            shade = 0.5 + 0.5 * np.clip(-dvs / (half + 1e-3), -1, 1)  # lit from one side
            scol = JUICE[None, None] * (1 - shade[..., None] * 0.6) + JUICE_LIGHT[None, None] * shade[..., None] * 0.6
            hl = np.exp(-((dvs + half * 0.45) / (half * 0.22 + 1e-3)) ** 2) * ss(0.15, 0.5, tt) * 0.55
            scol = scol * (1 - hl[..., None]) + SHINE[None, None] * hl[..., None]
            over(layer, scol, core)
            br = wid * rng.uniform(0.30, 0.40)  # the bead on the tip
            bd = np.sqrt(dvs ** 2 + ((h - top) / 1.1) ** 2)
            over(layer, juice_drop_shade(dvs / br, (h - top) / br), ss(br + 0.003, br - 0.003, bd))
            dr = wid * rng.uniform(0.26, 0.36)
            dh = min(top + br + dr * rng.uniform(1.5, 2.3), 0.47 - dr * 1.15)  # stays inside this half of the band
            second = rng.uniform() < 0.6
            dr2 = dr * rng.uniform(0.45, 0.65)
            dh2 = dh + dr * rng.uniform(1.5, 2.2)
            off = rng.uniform(-0.6, 0.6) * wid
            if dh - dr * 1.15 > top + br * 1.1:  # a gap between the bead and the drop flying off it
                dd = np.sqrt((dvs / 1.0) ** 2 + ((h - dh) / 1.15) ** 2)
                drop = ss(dr + 0.003, dr - 0.003, dd)
                dcol = juice_drop_shade(dvs / dr, (h - dh) / dr)
                over(layer, dcol, drop)
                if second and dh2 + dr2 * 1.15 < 0.48:  # a second, smaller drop further out
                    dd2 = np.sqrt(((dvs - off) / 1.0) ** 2 + ((h - dh2) / 1.15) ** 2)
                    over(layer, juice_drop_shade((dvs - off) / dr2, (h - dh2) / dr2), ss(dr2 + 0.003, dr2 - 0.003, dd2))
        # this side only
        keep = (h >= -0.004)[..., None]
        img = np.where(keep, layer, img)
    # the ground line itself: fully opaque, a touch darker
    g = np.exp(-((u - 0.5) / 0.02) ** 2)
    img[..., :3] = img[..., :3] * (1 - 0.12 * g[..., None]) + JUICE_DEEP[None, None] * 0.12 * g[..., None]
    img[..., 3] = np.maximum(img[..., 3], g * 0.95)
    return img.astype(np.float32)


def juice_drop_shade(dx, dy):
    """Colour of a drop at its local (dx, dy) in drop radii: rim darker, highlight up and to one side."""
    r = np.sqrt(dx * dx + dy * dy)
    t = np.clip(1 - r, 0, 1)
    col = JUICE_DEEP[None, None] * (1 - ss(0.0, 0.6, t)[..., None]) + JUICE[None, None] * ss(0.0, 0.6, t)[..., None]
    hl = np.exp(-(((dx + 0.3) / 0.25) ** 2 + ((dy - 0.35) / 0.2) ** 2))
    return col * (1 - hl[..., None]) + SHINE[None, None] * hl[..., None]


# ---- 3. the juice puddle that fills the area (ground decal) -------------------------------------------------------
def juice_puddle(S=1024, seed=3, fill=0.93):
    """Ground decal for kelvin_ice_grenade_ground_projected: a juice puddle whose wavy edge sits at `fill` of the
    decal's radius (the decal is as wide as the area), with juice tongues poking out, a bright meniscus just inside
    the edge, a dark outline, droplets outside and a few wet glints. Lighter, thinner juice in the middle, deeper
    towards the edge. Alpha about 0.55-0.65 inside and up to 0.95 on the rim, before the particle's own alpha."""
    rng = np.random.default_rng(seed)
    x, y = _grid(S)
    r = np.sqrt(x * x + y * y)
    th = np.arctan2(y, x)
    edge = np.full_like(r, fill)
    for k, amp in ((3, 0.012), (5, 0.010), (9, 0.008), (17, 0.006), (31, 0.004)):
        edge += amp * np.sin(k * th + rng.uniform(0, 6.28))
    for _ in range(9):  # juice tongues
        c = rng.uniform(-math.pi, math.pi)
        w = rng.uniform(0.05, 0.12)
        d = np.angle(np.exp(1j * (th - c)))
        edge += rng.uniform(0.012, 0.03) * np.exp(-(d / w) ** 2)
    edge = np.minimum(edge, 0.985)
    inside = np.clip((edge - r) / 0.006, 0, 1)
    depth_in = np.clip((edge - r) / 0.10, 0, 1)
    t = np.clip(r / fill, 0, 1)
    col = JUICE_LIGHT[None, None] * (1 - t[..., None] ** 2) + JUICE[None, None] * t[..., None] ** 2
    sw = fbm(x * 5 + 3, y * 5 - 2, seed + 1, 4)
    col = col * (0.90 + 0.18 * sw[..., None])
    rim_band = np.exp(-((edge - r - 0.016) / 0.008) ** 2)
    out_line = np.exp(-((edge - r - 0.002) / 0.004) ** 2)
    col = col * (1 - 0.55 * out_line[..., None]) + JUICE_DEEP[None, None] * 0.6 * out_line[..., None]
    col = col + np.array([1.0, 0.9, 0.6], np.float32)[None, None] * 0.55 * rim_band[..., None]
    ripple = 0.5 + 0.5 * np.cos(r / fill * 2 * math.pi * 5 + 2.5 * sw)
    thick = ss(0.55, 0.8, fbm(x * 3 - 7, y * 3 + 1, seed + 2, 3))
    col = col * (1 - 0.18 * thick[..., None]) + JUICE_DEEP[None, None] * 0.18 * thick[..., None]
    col = col * (0.96 + 0.05 * ripple[..., None])
    a = inside * (0.55 + 0.12 * thick + 0.03 * ripple + 0.18 * (1 - depth_in) + 0.3 * rim_band)
    for _ in range(70):  # droplets just outside the edge
        ang = rng.uniform(-math.pi, math.pi)
        rr = min(fill + rng.uniform(0.03, 0.065), 0.975)
        cx, cy = rr * math.cos(ang), rr * math.sin(ang)
        rad = rng.uniform(0.004, 0.011)
        m = np.clip((rad - np.sqrt((x - cx) ** 2 + (y - cy) ** 2)) / 0.002, 0, 1)
        col = col * (1 - m[..., None]) + (JUICE * 1.05)[None, None] * m[..., None]
        a = np.maximum(a, m * 0.9)
    for _ in range(14):  # wet glints
        ang = rng.uniform(-math.pi, math.pi)
        rr = fill * math.sqrt(rng.uniform(0.02, 0.9))
        cx, cy = rr * math.cos(ang), rr * math.sin(ang)
        L, Wd = rng.uniform(0.015, 0.04), rng.uniform(0.003, 0.006)
        ca, sa = math.cos(ang + 1.3), math.sin(ang + 1.3)
        uu = (x - cx) * ca + (y - cy) * sa
        vv = -(x - cx) * sa + (y - cy) * ca
        g = np.exp(-(uu / L) ** 2 - (vv / Wd) ** 2) * inside
        col = col * (1 - 0.8 * g[..., None]) + SHINE[None, None] * 0.9 * g[..., None]
    a = a * ss(0.995, 0.975, r)  # nothing reaches the decal's border
    return np.dstack([np.clip(col, 0, 1), np.clip(a, 0, 1)]).astype(np.float32)


# ---- 4. juice film for the burst bubble ----------------------------------------------------------------------------
def juice_film(S=512, seed=8):
    """Colour texture for the burst bubble (kelvin_ice_grenade_explosion_model*.vmat, additive): a thin juice film,
    seamless in both directions, with drips running down (V) and a few light swirls. The bubble's material tiles it
    1.5 times around."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = (xx + 0.5) / S
    v = (yy + 0.5) / S
    n = fbm(u * 6, v * 6, seed, 4, wrap_y=6)
    # seamless in u as well: blend with a copy shifted by half a tile
    n2 = fbm(((u + 0.5) % 1.0) * 6, v * 6, seed, 4, wrap_y=6)
    wu = np.abs(u - 0.5) * 2
    n = n * (1 - ss(0.6, 1.0, wu)) + n2 * ss(0.6, 1.0, wu)
    col = JUICE[None, None] * (1 - ss(0.35, 0.75, n)[..., None]) + JUICE_LIGHT[None, None] * ss(0.35, 0.75, n)[..., None]
    a = 0.32 + 0.3 * ss(0.3, 0.8, n)
    swirl = np.exp(-((np.sin((u * 2 + n * 1.6) * 2 * math.pi) - 0.85) / 0.06) ** 2) * 0.22
    col = col * (1 - swirl[..., None]) + SHINE[None, None] * swirl[..., None]
    a = np.maximum(a, swirl * 1.6)
    for _ in range(22):  # drips: thicker juice running down, wobbling a little, with a round drop at the end
        cx = rng.uniform(0, 1)
        v0 = rng.uniform(0, 1)
        ln = rng.uniform(0.07, 0.2)
        wd = rng.uniform(3.0, 6.0) / S
        dvv = (v - v0) % 1.0
        along = dvv / ln
        wob = 0.006 * np.sin(along * 5.0 + cx * 20)
        du = np.abs(((u - cx - wob + 0.5) % 1.0) - 0.5)
        m = ss(wd + 1.5 / S, wd - 1.5 / S, du * (1.0 + 0.5 * along)) * ss(1.02, 0.98, along)
        bulb = np.sqrt(du ** 2 + ((dvv - ln) / 1.2) ** 2)
        m = np.maximum(m, ss(1.5 * wd + 1.5 / S, 1.5 * wd - 1.5 / S, bulb))
        edge = m * (1 - ss(0.2, 0.9, 1 - du / (wd * 1.6)))  # darker sides, lighter middle
        col = col * (1 - 0.7 * m[..., None]) + (JUICE * 0.7 + SHINE * 0.3)[None, None] * 0.7 * m[..., None]
        col = col * (1 - 0.4 * edge[..., None]) + JUICE_DEEP[None, None] * 0.4 * edge[..., None]
        a = np.maximum(a, m * 0.9)
    return np.dstack([np.clip(col, 0, 1), np.clip(a, 0, 1)]).astype(np.float32)


TEXTURES = {
    "mango_juice_drop": juice_drop,
    "mango_juice_crown": juice_crown,
    "mango_juice_puddle": juice_puddle,
    "mango_juice_film": juice_film,
}


if __name__ == "__main__":
    out_dir = os.path.join(config.TEX_DIR, "skill1_preview")
    os.makedirs(out_dir, exist_ok=True)
    images = {}
    for name, painter in TEXTURES.items():
        images[name] = to_image(painter())
        images[name].save(os.path.join(out_dir, f"{name}.png"))
    contact_sheet(images).save(os.path.join(out_dir, "_sheet.png"))
    print("Wrote", out_dir)
