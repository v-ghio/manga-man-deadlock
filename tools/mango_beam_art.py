"""Procedural art for Skill 3 (the beam): a twisted jet of overripe ("passada") mango juice, whole overripe mangoes
with the 7K sticker that surf the beam, a mould "pof" at the hit point, short juice splashes and cartoon fruit flies
that land on the enemy. Everything is drawn here with numpy / PIL / cv2, except the 7K sticker, which is the same
assets/mango_pack_sticker_7k.png the mango backpack uses.

Each painter returns straight-alpha RGBA floats in 0..1 (H, W, 4); to_image() turns that into a PIL image with the
colours bled under the transparent pixels, so the mip maps do not get dark fringes.

Run this file to write the textures and a contact sheet to work/textures/skill3_preview/.
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

import config

STICKER_PNG = os.path.join(config.ASSETS_DIR, "mango_pack_sticker_7k.png")


# ---- small helpers -----------------------------------------------------------------------------------------
def ss(e0, e1, x):
    """smoothstep (works for e0 > e1 too)."""
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def over(dst, rgb, a):
    """Composite straight `rgb` (H, W, 3 or 3) with alpha `a` (H, W) over `dst` (H, W, 4, straight alpha), in place."""
    a = np.clip(a, 0.0, 1.0)[..., None]
    da = dst[..., 3:4]
    oa = a + da * (1 - a)
    dst[..., :3] = (rgb * a + dst[..., :3] * da * (1 - a)) / np.maximum(oa, 1e-6)
    dst[..., 3:4] = oa
    return dst


def poly_mask(pts, S, ss_=4):
    m = Image.new("L", (S * ss_, S * ss_), 0)
    ImageDraw.Draw(m).polygon([(x * ss_, y * ss_) for x, y in pts], fill=255)
    return np.asarray(m.resize((S, S), Image.Resampling.LANCZOS), np.float32) / 255.0


def line_mask(pts, width, S, ss_=4):
    m = Image.new("L", (S * ss_, S * ss_), 0)
    ImageDraw.Draw(m).line([(x * ss_, y * ss_) for x, y in pts], fill=255, width=max(1, int(round(width * ss_))))
    return np.asarray(m.resize((S, S), Image.Resampling.LANCZOS), np.float32) / 255.0


def to_image(rgba: np.ndarray) -> Image.Image:
    """Float RGBA (straight alpha) -> PIL RGBA, with each transparent pixel's colour copied from the nearest visible
    pixel (alpha stays 0 there) so filtering and mip maps never pull in black."""
    a = rgba[..., 3]
    rgb = rgba[..., :3].copy()
    hidden = a < 0.02
    if hidden.any() and (~hidden).any():
        _, (iy, ix) = distance_transform_edt(hidden, return_indices=True)
        rgb[hidden] = rgb[iy[hidden], ix[hidden]]
    out = np.dstack([rgb, a])
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA")


# ---- 1. the juice jet (rope texture) -----------------------------------------------------------------------
def juice_beam(size=512, seed=7, stretch=2.5):
    """Rope texture for the beam: U across (0..1), V along it (tiles). In game one tile covers about 40 units
    across and 100 along (m_flTextureVWorldSize 100), so round features are painted squashed `stretch` times in V.
    Two amber juice ribbons twist around each other (one turn per tile), with a few brown "passada" spots, small
    white mould tufts on the outer edges, spore dots and an olive haze."""
    S = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = (xx + 0.5) / S
    v = (yy + 0.5) / S
    img = np.zeros((S, S, 4), np.float32)
    # olive haze
    halo = np.exp(-((u - 0.5) / 0.20) ** 2) * 0.42
    halo *= 0.85 + 0.15 * np.sin(2 * np.pi * (v * 3 + 0.2))
    over(img, np.array([0.40, 0.50, 0.12]), halo)
    # two intertwined ribbons, sorted per pixel by depth with a soft swap
    layers = []
    for ph, w, shade in ((0.0, 0.085, 1.0), (math.pi, 0.075, 0.92)):
        cen = 0.5 + 0.075 * np.sin(2 * np.pi * v + ph)
        depth = np.cos(2 * np.pi * v + ph)  # > 0 in front
        width = w * (0.85 + 0.15 * depth)
        d = (u - cen) / width
        inside = 1 - ss(0.86, 1.0, np.abs(d))
        t2 = (np.abs(d) ** 2)[..., None]
        base = np.array([0.95, 0.56, 0.11]) * (1 - t2 * 0.55) + np.array([0.55, 0.26, 0.05]) * (t2 * 0.55)
        hl = np.exp(-((d + 0.35) / 0.16) ** 2)[..., None]
        base = base * (1 - hl * 0.55) + np.array([1.0, 0.86, 0.52]) * hl * 0.55
        rgb = np.clip(base * ((0.80 + 0.20 * depth)[..., None] * shade), 0, 1)
        layers.append((depth, rgb, inside))
    (d0, r0, a0), (d1, r1, a1) = layers
    w0 = ss(-0.25, 0.25, d0 - d1)[..., None]  # 1 -> ribbon 0 in front

    def comp(back_rgb, back_a, front_rgb, front_a):
        im = img.copy()
        over(im, back_rgb, back_a)
        shadow = cv2.GaussianBlur(front_a.astype(np.float32), (0, 0), 3) * back_a * 0.30
        im[..., :3] *= 1 - shadow[..., None]
        over(im, front_rgb, front_a)
        return im

    img = comp(r1, a1, r0, a0) * w0 + comp(r0, a0, r1, a1) * (1 - w0)
    stream = np.clip(np.maximum(a0, a1), 0, 1)
    # "passada" spots on the ribbons (squashed in V so they read round in game)
    spots = np.zeros((S, S), np.float32)
    for _ in range(9):
        cu, cv_ = rng.uniform(0.40, 0.60), rng.uniform(0, 1)
        ru = rng.uniform(0.010, 0.022)
        rv = ru / stretch
        for dv in (-1, 0, 1):
            e = ((u - cu) / ru) ** 2 + ((v - cv_ - dv) / rv) ** 2
            spots = np.maximum(spots, 1 - ss(0.6, 1.0, e))
    spots *= stream
    img[..., :3] = img[..., :3] * (1 - spots[..., None] * 0.75) + np.array([0.42, 0.20, 0.05]) * spots[..., None] * 0.75
    # soft white-green mould tufts on the outer edges of the stream
    fuzz = np.zeros((S, S), np.float32)
    ntuft = 7
    for k in range(ntuft):
        side = -1 if k % 2 == 0 else 1
        cv_ = (k + rng.uniform(0.1, 0.9)) / ntuft
        cu = 0.5 + side * (0.075 * abs(math.sin(2 * math.pi * cv_)) + 0.085)
        for _ in range(7):
            pu = cu + rng.normal(0, 0.016) + side * rng.uniform(0, 0.02)
            pv = cv_ + rng.normal(0, 0.016)
            r = rng.uniform(0.012, 0.024)
            for dv in (-1, 0, 1):
                e = ((u - pu) / r) ** 2 + ((v - pv - dv) / (r / stretch * 1.6)) ** 2
                fuzz = np.maximum(fuzz, (1 - ss(0.3, 1.0, e)) * rng.uniform(0.75, 1.0))
    fshade = 0.86 + 0.14 * np.clip(cv2.GaussianBlur(fuzz, (0, 0), 2) * 1.2, 0, 1)
    over(img, np.array([0.86, 0.94, 0.72]) * fshade[..., None], fuzz * 0.92)
    # spore dots
    dots = np.zeros((S, S), np.float32)
    for _ in range(16):
        side = rng.choice([-1, 1])
        cu, cv_ = 0.5 + side * rng.uniform(0.17, 0.30), rng.uniform(0, 1)
        r = rng.uniform(0.004, 0.008)
        for dv in (-1, 0, 1):
            e = ((u - cu) / r) ** 2 + ((v - cv_ - dv) / (r / stretch * 1.4)) ** 2
            dots = np.maximum(dots, 1 - ss(0.5, 1.0, e))
    over(img, np.array([0.80, 0.93, 0.48]), dots * 0.9)
    img[..., 3] *= 1 - ss(0.30, 0.46, np.abs(u - 0.5))  # fade out at the rope's borders
    return np.clip(img, 0, 1)


# ---- 2. the whole overripe mango that surfs the beam ---------------------------------------------------------
def mango_outline(cx, cy, L, Wd, ang_deg, n=200):
    """Mango silhouette: one flatter side, a rounder belly and a slightly pointed tip."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = np.cos(t) + 0.06 * np.sin(2 * t)
    y = np.sin(t) * (1.0 + 0.18 * np.cos(t)) + 0.10 * np.cos(2 * t) - 0.12 * (np.cos(t) > 0) * np.cos(t) ** 3
    px, py = x * L * 0.5, y * Wd * 0.5
    a = math.radians(ang_deg)
    return list(zip(px * math.cos(a) - py * math.sin(a) + cx, px * math.sin(a) + py * math.cos(a) + cy))


def _load_sticker() -> np.ndarray:
    return np.asarray(Image.open(STICKER_PNG).convert("RGBA"), np.float32) / 255.0


def mango_surfer(S=512, seed=3, sticker=True, outline=True):
    """A whole overripe mango seen from the side: green shoulder, golden body, red-orange blush, a few round brown
    spots with bruised rims, one cotton-like mould tuft, a gloss line, the woody stalk with one long mango leaf, the
    7K sticker and a dark cartoon outline so it reads at a distance."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    img = np.zeros((S, S, 4), np.float32)
    cx, cy, L, Wd, ang = S * 0.50, S * 0.53, S * 0.74, S * 0.52, -24
    body = poly_mask(mango_outline(cx, cy, L, Wd, ang), S)
    a = math.radians(ang)
    ax_u = np.array([math.cos(a), math.sin(a)])
    ax_v = np.array([-math.sin(a), math.cos(a)])

    def at(fu, fv):
        """Point at (fu, fv) in the fruit's frame (-1..1 along / across) -> pixel coordinates."""
        return (cx + fu * L * 0.5 * ax_u[0] + fv * Wd * 0.5 * ax_v[0], cy + fu * L * 0.5 * ax_u[1] + fv * Wd * 0.5 * ax_v[1])

    lu = ((xx - cx) * ax_u[0] + (yy - cy) * ax_u[1]) / (L * 0.5)  # -1 stalk end .. +1 tip
    lv = ((xx - cx) * ax_v[0] + (yy - cy) * ax_v[1]) / (Wd * 0.5)  # -1 top .. +1 belly
    green, gold = np.array([0.58, 0.66, 0.16]), np.array([0.98, 0.74, 0.16])
    orange, red = np.array([0.96, 0.46, 0.10]), np.array([0.82, 0.20, 0.12])
    t_len = np.clip((lu + 1) / 2, 0, 1)[..., None]
    col = green * (1 - ss(0.0, 0.45, t_len)) + gold * ss(0.0, 0.45, t_len)
    blush = (ss(0.1, -0.7, lv) * ss(-0.9, 0.2, lu))[..., None]
    col = col * (1 - blush * 0.9) + (orange * 0.45 + red * 0.55) * blush * 0.9
    col = col * np.clip(1.05 - 0.30 * (lv + 0.2) - 0.12 * lu * 0.9, 0.55, 1.15)[..., None]  # lit from top-left
    spots = np.zeros((S, S), np.float32)
    for su, sv, sr in [(0.25, -0.15, 0.085), (0.55, 0.25, 0.060), (-0.10, 0.35, 0.050), (0.05, -0.30, 0.040),
                       (0.40, -0.35, 0.035), (-0.35, -0.05, 0.030)]:
        px, py = at(su, sv)
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / (sr * S)
        spots = np.maximum(spots, 1 - ss(0.55, 1.0, d))
    col = col * (1 - spots[..., None] * 0.85) + np.array([0.40, 0.20, 0.06]) * spots[..., None] * 0.85
    ring = np.clip(cv2.GaussianBlur(spots, (0, 0), S / 110) - spots, 0, 1) * 0.6
    col = col * (1 - ring[..., None] * 0.35)
    over(img, np.clip(col, 0, 1), body)
    # mould tuft near the tip, on the belly side
    fuzz = np.zeros((S, S), np.float32)
    fx, fy = at(0.62, 0.42)
    for _ in range(16):
        a2, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0, S * 0.055)
        px, py = fx + rr * math.cos(a2), fy + rr * math.sin(a2) * 0.7
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / (rng.uniform(0.020, 0.036) * S)
        fuzz = np.maximum(fuzz, 1 - ss(0.55, 1.0, d))
    fuzz *= np.clip(body * 1.6, 0, 1) * 0.6 + 0.4 * (cv2.GaussianBlur(body, (0, 0), 6) > 0.3)
    fshade = np.clip(0.80 + 0.25 * (1 - (yy - fy) / (S * 0.08)), 0.75, 1.0)
    over(img, np.array([0.93, 0.97, 0.88]) * fshade[..., None], fuzz)
    # gloss line
    hx, hy = at(-0.25, -0.45)
    dh = (((xx - hx) * ax_u[0] + (yy - hy) * ax_u[1]) / (S * 0.13)) ** 2 + \
         (((xx - hx) * ax_v[0] + (yy - hy) * ax_v[1]) / (S * 0.04)) ** 2
    over(img, np.array([1.0, 0.98, 0.9]), (1 - ss(0.2, 1.0, dh)) * 0.55 * body)
    # stalk and one long lance-shaped leaf
    sx, sy = at(-0.96, -0.22)
    tip = (sx - S * 0.07, sy - S * 0.07)
    stem = line_mask([(sx, sy), tip], S * 0.028, S)
    over(img, np.array([0.36, 0.22, 0.10]), stem)
    bx, by = tip
    la = math.radians(-58)
    Ll, Lw = S * 0.40, S * 0.085
    tl = np.linspace(0, 1, 60)
    half = Lw * 0.5 * np.sin(np.pi * tl ** 0.8) * (1 - 0.15 * tl)
    cxl, cyl = bx + tl * Ll * math.cos(la), by + tl * Ll * math.sin(la)
    nxl, nyl = -math.sin(la), math.cos(la)
    bend = tl ** 2 * S * 0.05
    left = [(cxl[i] + nxl * (half[i] + bend[i]), cyl[i] + nyl * (half[i] + bend[i])) for i in range(60)]
    right = [(cxl[i] - nxl * (half[i] - bend[i]), cyl[i] - nyl * (half[i] - bend[i])) for i in range(60)]
    leaf = poly_mask(left + right[::-1], S)
    lit_side = (((xx - bx) * nxl + (yy - by) * nyl) > 0).astype(np.float32)
    over(img, np.array([0.16, 0.46, 0.16]) * (0.85 + 0.3 * lit_side[..., None]), leaf)
    mid = line_mask([(cxl[i] + nxl * bend[i], cyl[i] + nyl * bend[i]) for i in range(56)], S * 0.008, S)
    over(img, np.array([0.55, 0.78, 0.35]), mid * leaf)
    # the 7K sticker, along the fruit's long axis
    if sticker:
        st = _load_sticker()
        sw = int(S * 0.24)
        sh = int(round(sw * st.shape[0] / st.shape[1]))
        st_img = Image.fromarray((st * 255).astype(np.uint8), "RGBA").resize((sw, sh), Image.Resampling.LANCZOS)
        st_img = st_img.rotate(-ang, resample=Image.Resampling.BICUBIC, expand=True)
        layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        px, py = at(0.05, -0.05)
        layer.paste(st_img, (int(round(px - st_img.width / 2)), int(round(py - st_img.height / 2))), st_img)
        la_ = np.asarray(layer, np.float32) / 255.0
        over(img, la_[..., :3], la_[..., 3] * body)
    if outline:
        full = np.clip(np.maximum.reduce([body, leaf, stem]), 0, 1)
        k = max(3, int(round(S * 15 / 512)) | 1)
        dil = cv2.GaussianBlur(cv2.dilate(full, np.ones((k, k), np.uint8)), (0, 0), 1.4 * S / 512)
        over(img, np.array([0.20, 0.10, 0.04]), np.clip(dil - full, 0, 1))
    return np.clip(img, 0, 1)


# ---- 3a. the mould "pof" at the hit point ----------------------------------------------------------------------
def spore_puff(S=512, seed=5):
    """A round, lumpy cloud of pale mould spores lit from the top-left, olive at the bottom, with spore dots around
    it and three orange juice drops flying out."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    img = np.zeros((S, S, 4), np.float32)
    cloud = np.zeros((S, S), np.float32)
    shade = np.zeros((S, S), np.float32)
    for bx, by, br in [(0.50, 0.52, 0.20), (0.34, 0.56, 0.15), (0.66, 0.57, 0.15), (0.42, 0.38, 0.15), (0.60, 0.38, 0.14),
                       (0.26, 0.44, 0.10), (0.75, 0.46, 0.10), (0.50, 0.68, 0.12), (0.36, 0.70, 0.09), (0.64, 0.71, 0.09)]:
        d = np.sqrt((xx - bx * S) ** 2 + (yy - by * S) ** 2) / (br * S)
        m = 1 - ss(0.85, 1.0, d)
        cloud = np.maximum(cloud, m)
        lit = np.clip(1.0 - 0.35 * ((xx - bx * S) * 0.5 + (yy - by * S)) / (br * S), 0.55, 1.15)
        shade = np.where(m > 0.5, np.maximum(shade, lit * m), shade)
    rgb = np.array([0.88, 0.95, 0.78]) * np.clip(shade, 0.6, 1.1)[..., None]
    bottom = ss(0.45, 0.85, yy / S)[..., None]
    rgb = rgb * (1 - bottom * 0.35) + np.array([0.62, 0.72, 0.30]) * bottom * 0.35
    rim = cv2.GaussianBlur(cloud, (0, 0), S / 90)
    over(img, np.clip(rgb, 0, 1), np.clip(np.maximum(cloud, rim * 0.8), 0, 1) * 0.96)
    for _ in range(18):
        a, rr = rng.uniform(0, 2 * np.pi), rng.uniform(0.30, 0.46) * S
        px, py = S / 2 + rr * math.cos(a), S / 2 + rr * math.sin(a) * 0.85
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / (rng.uniform(0.008, 0.016) * S)
        over(img, np.array([0.80, 0.92, 0.50]), (1 - ss(0.5, 1.0, d)) * 0.95)
    for px, py, r, ang in [(0.20, 0.25, 0.028, 40), (0.83, 0.30, 0.024, -35), (0.78, 0.86, 0.022, -140)]:
        px, py, r = px * S, py * S, r * S
        a = math.radians(ang)
        du = ((xx - px) * math.cos(a) + (yy - py) * math.sin(a)) / r
        dv = (-(xx - px) * math.sin(a) + (yy - py) * math.cos(a)) / r
        drop = (du ** 2 + dv ** 2 < 1) | ((du < 0) & (du > -2.2) & (np.abs(dv) < (1 + du / 2.2)))
        dm = cv2.GaussianBlur(drop.astype(np.float32), (0, 0), S / 512)
        over(img, np.array([0.98, 0.62, 0.10]), dm)
        over(img, np.array([1.0, 0.92, 0.6]), (1 - ss(0.2, 0.6, np.sqrt((du - 0.3) ** 2 + (dv + 0.35) ** 2))) * dm * 0.8)
    return np.clip(img, 0, 1)


# ---- 3b. the cartoon fruit fly ---------------------------------------------------------------------------------
def fruit_fly(S=512):
    """A cute fruit fly seen from above: round tan body with two dark bands, big red eyes, clear wings folded back,
    thin legs and antennae, dark outline."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    cx, cy = S * 0.5, S * 0.47

    def ell(px, py, rx, ry, ang=0.0):
        a = math.radians(ang)
        du = ((xx - px) * math.cos(a) + (yy - py) * math.sin(a)) / rx
        dv = (-(xx - px) * math.sin(a) + (yy - py) * math.cos(a)) / ry
        d = np.sqrt(du ** 2 + dv ** 2)
        return 1 - ss(0.88, 1.0, d), d, du, dv

    img = np.zeros((S, S, 4), np.float32)
    legs = []
    for side in (-1, 1):
        for k, yo in enumerate((0.02, 0.08, 0.14)):
            legs.append([(cx + side * S * 0.06, cy + yo * S), (cx + side * S * (0.16 + 0.015 * k), cy + (yo + 0.05) * S),
                         (cx + side * S * (0.19 + 0.02 * k), cy + (yo + 0.13) * S)])
    leg_m = np.zeros((S, S), np.float32)
    for pts in legs:
        leg_m = np.maximum(leg_m, line_mask(pts, S * 0.012, S))
    over(img, np.array([0.30, 0.18, 0.08]), leg_m)
    shade = np.clip(1.12 - 0.55 * (xx - cx) / S - 0.35 * (yy - cy) / S, 0.65, 1.2)[..., None]
    ab, _, _, dv = ell(cx, cy + S * 0.13, S * 0.115, S * 0.135)
    band = ((dv > 0.35) & (dv < 0.50)) | ((dv > 0.66) & (dv < 0.80))
    ab_rgb = np.where(band[..., None], np.array([0.42, 0.25, 0.10]), np.array([0.86, 0.66, 0.36]))
    over(img, np.clip(ab_rgb * shade, 0, 1), ab)
    th, _, _, _ = ell(cx, cy - S * 0.015, S * 0.10, S * 0.09)
    over(img, np.clip(np.array([0.74, 0.52, 0.26]) * shade, 0, 1), th)
    wings = np.zeros((S, S, 4), np.float32)
    for side in (-1, 1):
        wx, wy, wa = cx + side * S * 0.085, cy + S * 0.17, side * 14
        w, d, _, _ = ell(wx, wy, S * 0.075, S * 0.19, wa)
        over(wings, np.array([0.90, 0.95, 1.0]), w * 0.50)
        over(wings, np.array([0.30, 0.34, 0.40]), np.clip(1 - np.abs(d - 0.94) / 0.08, 0, 1) * (d < 1.04) * 0.75)
        ca, sa = math.cos(math.radians(wa)), math.sin(math.radians(wa))
        vein = np.clip(1 - np.abs((xx - wx) * ca + (yy - wy) * sa) / (1.4 * S / 256), 0, 1) * w
        over(wings, np.array([0.55, 0.60, 0.68]), vein * 0.5)
    over(img, wings[..., :3], wings[..., 3])
    hd, _, _, _ = ell(cx, cy - S * 0.115, S * 0.085, S * 0.07)
    over(img, np.array([0.66, 0.46, 0.22]), hd)
    for side in (-1, 1):
        e, _, _, _ = ell(cx + side * S * 0.068, cy - S * 0.13, S * 0.058, S * 0.064)
        over(img, np.array([0.88, 0.12, 0.10]), e)
        g, _, _, _ = ell(cx + side * S * 0.055 - S * 0.014, cy - S * 0.152, S * 0.017, S * 0.019)
        over(img, np.array([1.0, 0.9, 0.85]), g * 0.95)
    ant = np.zeros((S, S), np.float32)
    for side in (-1, 1):
        ant = np.maximum(ant, line_mask([(cx + side * S * 0.02, cy - S * 0.17), (cx + side * S * 0.05, cy - S * 0.235)],
                                        S * 0.012, S))
    over(img, np.array([0.30, 0.18, 0.08]), ant)
    k = max(3, int(round(S * 5 / 256)) | 1)
    dil = cv2.GaussianBlur(cv2.dilate((img[..., 3] > 0.3).astype(np.float32), np.ones((k, k), np.uint8)), (0, 0),
                           0.8 * S / 256)
    out = np.zeros_like(img)
    over(out, np.array([0.14, 0.08, 0.04]), dil * 0.9)
    over(out, img[..., :3], img[..., 3])
    return np.clip(out, 0, 1)


# ---- 3c. short juice splash (trail texture) ----------------------------------------------------------------------
def juice_streak(size=512, w=128, h=512):
    """Teardrop of juice for the hit-point trails: U across, V along the trail with the round drop at v = 0 and the
    thinning tail towards v = 1. Painted narrow (w x h) and stretched to a square texture, as the trail renderer
    maps the whole texture onto the trail."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx + 0.5) / w - 0.5
    v = (yy + 0.5) / h
    head_r = 0.30
    width = np.where(v < 0.14, np.sqrt(np.clip(1 - ((v - 0.14) / 0.14) ** 2, 0, 1)) * head_r,
                     head_r * np.clip(1 - (v - 0.14) / 0.86, 0, 1) ** 1.3)
    a = (1 - ss(0.75, 1.0, np.abs(u) / np.maximum(width, 1e-3))) * (width > 0.004)
    rgb = np.array([0.98, 0.60, 0.10]) * (1 - 0.25 * ss(0.1, 0.9, v))[..., None]
    hl = (np.exp(-((u + 0.08) / 0.06) ** 2) * ss(0.02, 0.08, v) * (1 - ss(0.2, 0.6, v)))[..., None]
    rgb = rgb * (1 - hl * 0.6) + np.array([1.0, 0.92, 0.62]) * hl * 0.6
    img = np.dstack([np.clip(rgb, 0, 1), np.clip(a * (1 - 0.6 * v), 0, 1)]).astype(np.float32)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC).clip(0, 1)


# ---- 3d. warm glow for the hit point ------------------------------------------------------------------------------
def warm_flare(S=512):
    """Soft round glow: near-white golden core, amber falloff. Neutral enough for the particle's colour to tint."""
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dist = np.sqrt((xx - (S - 1) / 2) ** 2 + (yy - (S - 1) / 2) ** 2) / (S * 0.49)
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    core = np.clip(1.0 - dist * 2.1, 0.0, 1.0) ** 1.6
    rgb = np.stack([np.clip(1.00 * glow + 1.0 * core, 0, 1), np.clip(0.74 * glow + 0.92 * core, 0, 1),
                    np.clip(0.30 * glow + 0.62 * core, 0, 1)], -1)
    rgb = rgb / np.maximum(glow[..., None], 1e-3)  # straight alpha: the colour is the glow's hue, alpha its strength
    return np.dstack([np.clip(rgb, 0, 1), glow]).astype(np.float32)


TEXTURES = {
    # texture name (materials/particle/abilities/kelvin/<name>.vtex) -> painter
    "rotten_mango_beam": juice_beam,
    "rotten_mango_surfer": mango_surfer,
    "rotten_mango_chunks": spore_puff,
    "rotten_mango_fruit_fly": fruit_fly,
    "rotten_mango_juice_streak": juice_streak,
    "rotten_mango_flare": warm_flare,
}


def contact_sheet(images: dict[str, Image.Image], cell=256) -> Image.Image:
    sheet = Image.new("RGBA", (cell * len(images), cell + 24), (40, 40, 40, 255))
    d = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(images.items()):
        bg = Image.new("RGBA", (cell, cell), (0, 0, 0, 255))
        for y in range(0, cell, 16):
            for x in range(0, cell, 16):
                if (x // 16 + y // 16) % 2:
                    bg.paste((70, 70, 70, 255), (x, y, x + 16, y + 16))
        bg.alpha_composite(im.resize((cell, cell), Image.Resampling.LANCZOS))
        sheet.paste(bg, (i * cell, 24))
        d.text((i * cell + 6, 6), name, fill=(230, 230, 230, 255))
    return sheet


if __name__ == "__main__":
    out_dir = os.path.join(config.TEX_DIR, "skill3_preview")
    os.makedirs(out_dir, exist_ok=True)
    ims = {}
    for name, fn in TEXTURES.items():
        ims[name] = to_image(fn())
        ims[name].save(os.path.join(out_dir, name + ".png"))
    contact_sheet(ims).save(os.path.join(out_dir, "_sheet.png"))
    print("wrote", out_dir)
