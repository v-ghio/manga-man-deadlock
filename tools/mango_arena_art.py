"""Inside of the ult dome ("Manga Gigante"): an arena ringed by mango trees.

Painted for the inner shell of the double-shell dome (mango_dome.py): whoever stands inside sees a
clearing walled in by leafy mango trees full of ripe mangoes, an orchard further back, bushes along the floor and
a round opening of sky overhead. It uses the drawing kit of outfit A (mango_tree_art.py) without the rot, with
brighter leaf colours.

The panorama is painted on one flat canvas in a stereographic projection of the upper half of the sphere, as seen
from the dome centre: the zenith in the middle, the horizon on the circle of radius 2. The projection keeps
shapes (it is conformal), so leaves and mangoes are drawn with the kit as they are; only their size grows towards
the horizon (scale 1 at the zenith, 2 at the horizon). bake_inner() samples the canvas onto the sphere's texture,
from the direction of each texel. For the game, canvas_to_texture() makes the texture of the inner shell and
stereo_uv() its texture coordinates; the texture reaches a little further than the canvas (TEX_EXTENT), so the
shell's coordinates never leave it, down to UV_CLAMP_DEG below the zenith, and below the floor it is transparent.

Angles here are in degrees: az = azimuth around the dome, el = elevation above the floor (90 = zenith).
"""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mango_tree_art as mta  # noqa: E402

C = mta.C
smoothstep = mta.smoothstep

# leaf palettes: dark half, lit half, shine, midrib, outline (mango_tree_art.draw_leaf looks them up by name)
mta.LEAF.update({
    "deep": (C(12, 46, 22), C(28, 82, 36), C(86, 140, 72), C(116, 160, 90), C(6, 26, 12)),
    "mid": (C(22, 74, 32), C(52, 124, 48), C(146, 196, 104), C(170, 208, 120), C(10, 38, 14)),
    "fresh": (C(36, 104, 40), C(84, 160, 58), C(184, 224, 122), C(204, 230, 140), C(14, 50, 18)),
    "lime": (C(76, 142, 42), C(140, 194, 70), C(224, 242, 160), C(228, 240, 168), C(34, 72, 20)),
    "bronze": (C(120, 46, 30), C(186, 92, 52), C(238, 170, 118), C(236, 176, 128), C(58, 18, 10)),
})

ARENA_SEED = 7
ARENA_RES = 640  # canvas pixels per unit (horizon circle radius = 2 units): ~22 px per degree at the horizon
EXTENT = 2.07  # canvas half size; a little past the horizon so the floor line is never cut
TEX_EXTENT = 2.20  # half size of the game texture: the canvas plus a transparent margin
UV_CLAMP_DEG = 95.0  # below the floor every texture coordinate stops here (radius 2.18 < TEX_EXTENT)
HAND = 1.0  # which way "right" turns on the canvas for someone standing inside (checked with the preview)
N_TREES = 9
FAR_ALPHA = 0.88  # the orchard further back lets a little of the real world through
CANOPY_ALPHA = 1.0
# sunnier mangoes than outfit A's (mostly yellow and orange, fewer dark red ones), so they show against the leaves
ARENA_VARIETY_WEIGHTS = np.array([0.14, 0.04, 0.30, 0.32, 0.20])

BARK_FAR = C(104, 88, 72)
FAR_DARK, FAR_MID, FAR_LIGHT = C(52, 100, 58), C(84, 138, 78), C(136, 182, 112)
CANOPY_BASE = (C(16, 52, 26), C(22, 64, 30), C(12, 42, 22))
GRASS = (C(46, 116, 44), C(88, 160, 60), C(132, 190, 78))


# ----------------------------------------------------------------------------- projection helpers
def to_xy(az: float, el: float) -> np.ndarray:
    th = math.radians(90.0 - el)
    r = 2.0 * math.tan(th / 2.0)
    a = math.radians(az)
    return np.array([r * math.cos(a), r * math.sin(a)], np.float32)


def scale(el: float) -> float:
    """Canvas units per radian at elevation el."""
    return 1.0 / math.cos(math.radians(90.0 - el) / 2.0) ** 2


def L(deg: float, el: float) -> float:
    """Canvas length of an angular length (degrees) at elevation el."""
    return math.radians(deg) * scale(el)


def frame(az: float, el: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit 'up' (towards the zenith) and 'right' (as seen from inside) on the canvas at (az, el)."""
    a = math.radians(az)
    up = -np.array([math.cos(a), math.sin(a)], np.float32)
    right = np.array([-math.sin(a), math.cos(a)], np.float32) * HAND
    return up, right


def at(az: float, el: float, d_right: float, d_up: float) -> np.ndarray:
    """Point offset by angular amounts (degrees) to the right and up of (az, el)."""
    up, right = frame(az, el)
    k = L(1.0, el)
    return to_xy(az, el) + right * d_right * k + up * d_up * k


def set_light(az: float, el: float) -> None:
    """Light from the upper left as seen from inside (the kit shades leaves and bark from mta.LIGHT2D)."""
    up, right = frame(az, el)
    v = 0.8 * up - 0.6 * right
    mta.LIGHT2D = (v / np.linalg.norm(v)).astype(np.float32)


def window(cv: mta.Canvas, pts: np.ndarray, pad: float) -> mta.Canvas:
    """A canvas that is a view into `cv` around `pts` (drawing on it draws on cv)."""
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    x0, y0 = p.min(0) - pad
    x1, y1 = p.max(0) + pad
    px0 = max(0, int(math.floor((x0 - cv.x0) * cv.res)))
    px1 = min(cv.w, int(math.ceil((x1 - cv.x0) * cv.res)))
    py0 = max(0, int(math.floor((cv.y1 - y1) * cv.res)))
    py1 = min(cv.h, int(math.ceil((cv.y1 - y0) * cv.res)))
    s = mta.Canvas.__new__(mta.Canvas)
    s.x0, s.x1 = cv.x0 + px0 / cv.res, cv.x0 + px1 / cv.res
    s.y0, s.y1 = cv.y1 - py1 / cv.res, cv.y1 - py0 / cv.res
    s.res = cv.res
    s.rgba = cv.rgba[py0:py1, px0:px1]
    s.h, s.w = s.rgba.shape[:2]
    return s


def blob(cv: mta.Canvas, center: np.ndarray, radius: float, rng, lumps: int = 9, wobble: float = 0.10) -> np.ndarray:
    """Mask of a lumpy round blob (a crown or a mass of foliage) on window `cv`."""
    t = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    ph = rng.uniform(0, 2 * math.pi, 3)
    r = radius * (1 + wobble * (np.sin(lumps * t + ph[0]) * 0.6 + np.sin((lumps + 3) * t + ph[1]) * 0.4)
                  + 0.04 * np.sin(23 * t + ph[2]))
    pts = center + np.stack([np.cos(t) * r, np.sin(t) * r], 1)
    return mta.fill(cv.h, cv.w, cv.px(pts))


# ----------------------------------------------------------------------------- pieces
def far_orchard(cv: mta.Canvas, rng) -> None:
    """A ring of round mango crowns further back, so the clearing looks walled in by an orchard."""
    az = 0.0
    while az < 360.0:
        el_c = rng.uniform(9.0, 13.5)
        rad = rng.uniform(5.5, 8.0)
        c = to_xy(az, el_c)
        R = L(rad, el_c)
        win = window(cv, [c], R * 1.6 + L(1, 0))
        up, right = frame(az, el_c)
        base = to_xy(az + rng.uniform(-0.5, 0.5), -0.5)
        tw = L(1.0, 4)
        trunk = np.stack([base - right * tw, c - right * tw * 0.6, c + right * tw * 0.6, base + right * tw])
        win.over(BARK_FAR, mta.fill(win.h, win.w, win.px(trunk)))
        light = _far_light(up, right)
        wx, wy = win.world_grid()
        lumps = [(right * rng.uniform(-0.45, 0.45) * R + up * rng.uniform(-0.25, 0.35) * R, R * rng.uniform(0.5, 0.7))
                 for _ in range(int(rng.integers(4, 7)))]
        for off, rr in sorted(lumps, key=lambda q: -float(q[0] @ up)):  # upper lumps first, lower ones on top
            cc = c + off
            mask = blob(win, cc, rr, rng, lumps=int(rng.integers(6, 10)))
            rel = np.stack([wx - cc[0], wy - cc[1]], -1) / rr
            lit = smoothstep(-0.9, 0.8, rel @ light)
            col = FAR_DARK + (FAR_MID - FAR_DARK) * lit[..., None]
            col = col + (FAR_LIGHT - col) * (smoothstep(0.6, 1.0, lit) * 0.55)[..., None]
            win.over(col, mask)
        az += rng.uniform(6.5, 9.0)


def _far_light(up, right):
    v = 0.8 * up - 0.6 * right
    return (v / np.linalg.norm(v)).astype(np.float32)


def canopy_mass(cv: mta.Canvas, az0: float, rng, n: int, el_lo: float, el_hi: float, spread: float) -> None:
    """Dark leafy mass behind everything in a tree's crown, so no hole shows between the leaves."""
    for _ in range(n):
        el = el_lo + (el_hi - el_lo) * rng.random() ** 1.3
        az = az0 + rng.normal(0, spread)
        rad = rng.uniform(4.0, 7.0)
        c = to_xy(az, el)
        R = L(rad, el)
        win = window(cv, [c], R * 1.3)
        col = CANOPY_BASE[rng.integers(len(CANOPY_BASE))]
        win.over(col, blob(win, c, R, rng, lumps=int(rng.integers(7, 12)), wobble=0.12))


def tree_wood(cv: mta.Canvas, az0: float, rng, carve_el: float | None = None) -> list[tuple[float, float]]:
    """Stout trunk, root flare and wide limbs of one near tree. Returns the (az, el) ends of limbs and twigs.

    With carve_el, '7K' in a heart is cut into the trunk at that height."""
    lean = rng.uniform(-1.5, 1.5)
    el_f = rng.uniform(10.5, 13.0)
    trunk_pts = [(az0, -0.8), (az0 + lean * 0.4, 5.0), (az0 + lean, el_f)]
    branches_ang = [(trunk_pts, 3.1, 2.3)]
    for side in (-1, 1):  # root flare
        branches_ang.append(([(az0 + lean * 0.1, 3.4), (az0 + side * 3.4, 0.6), (az0 + side * 5.6, -0.9)], 1.5, 0.6))
    ends = []
    fork = (az0 + lean, el_f - 1.0)
    n_limbs = int(rng.integers(2, 4))
    sides = [-1, 1] if n_limbs == 2 else [-1, 0.2, 1]
    for side in sides:
        e_az = az0 + lean + side * rng.uniform(10.0, 17.0)
        e_el = rng.uniform(29.0, 40.0)
        mid = (fork[0] + side * rng.uniform(4.0, 7.0), fork[1] + rng.uniform(6.0, 9.0))
        branches_ang.append(([fork, mid, (e_az, e_el)], 1.75 if side != 0.2 else 1.4, 0.75))
        ends.append((e_az, e_el))
        for _ in range(int(rng.integers(1, 3))):  # twigs from the limb into the crown
            u = rng.uniform(0.45, 0.8)
            s_az = mid[0] + (e_az - mid[0]) * u
            s_el = mid[1] + (e_el - mid[1]) * u
            t_az = s_az + np.sign(side if abs(side) > 0.5 else rng.uniform(-1, 1)) * rng.uniform(4.0, 9.0)
            t_el = s_el + rng.uniform(5.0, 10.0)
            branches_ang.append(([(s_az, s_el), (0.5 * (s_az + t_az), 0.5 * (s_el + t_el) + 1.0), (t_az, t_el)], 0.7, 0.3))
            ends.append((t_az, t_el))
    branches, pts = [], []
    for ctrl, w0, w1 in branches_ang:
        p = [to_xy(a, e) for a, e in ctrl]
        pts.extend(p)
        branches.append((p, L(w0, ctrl[0][1]), L(w1, ctrl[-1][1])))
    set_light(az0, 10.0)
    win = window(cv, pts, L(4.0, 0))
    objs = [mta.Branch(p, r0, r1, rng, lumpy=0.08) for p, r0, r1 in branches]
    wood = mta.draw_wood(win, objs, rng, rot=0.0, outline_px=3.0, line_scale=0.8)
    if carve_el is not None:
        carve_7k(win, wood, az0 + lean * carve_el / el_f, carve_el)
    return ends


LOBES = {  # body shadow colour, body lit colour, leaf palette on the shadow side, on the lit side
    "back": (C(12, 46, 24), C(34, 94, 42), "deep", "mid"),
    "mid": (C(18, 62, 30), C(56, 132, 52), "deep", "mid"),
    "front": (C(26, 82, 34), C(90, 166, 64), "mid", "fresh"),
    "bush": (C(18, 60, 28), C(70, 144, 56), "deep", "fresh"),
}


def lobe(cv: mta.Canvas, az: float, el: float, rad: float, rng, tone: str, hang: str = "down",
         n_edge: int | None = None, n_surf: int | None = None, leaf: float = 0.78) -> None:
    """A rounded lump of foliage, lit from the upper left, with long leaves hanging off its lower edge and a
    few lying on its lit side (no fans of leaves from one point)."""
    set_light(az, el)
    up, right = frame(az, el)
    c = to_xy(az, el)
    R = L(rad, el)
    win = window(cv, [c], R * 1.8)
    dark, lit_c, pal_dark, pal_lit = LOBES[tone]
    body = blob(win, c, R, rng, lumps=int(rng.integers(8, 12)), wobble=0.07)
    wx, wy = win.world_grid()
    rel = np.stack([wx - c[0], wy - c[1]], -1) / R
    shade = smoothstep(-0.95, 0.8, rel @ mta.LIGHT2D)
    col = dark + (lit_c - dark) * shade[..., None]
    grain = mta.noise(win.h, win.w, max(2, win.h / 12), max(2, win.w / 12), rng)
    win.over(col * (0.9 + 0.2 * grain[..., None]), body)
    gravity = -up if hang == "down" else up
    specs = []
    for _ in range(n_edge if n_edge is not None else int(6 + rad * 1.2)):
        a = rng.uniform(-1.3, 1.3)
        nrm = gravity * math.cos(a) + right * math.sin(a)
        p = c + nrm * R * rng.uniform(0.70, 0.88)
        d = nrm + gravity * rng.uniform(0.5, 1.1) + right * rng.uniform(-0.2, 0.2)
        d /= np.linalg.norm(d)
        lit = float(nrm @ mta.LIGHT2D)
        specs.append((0, lit, p, d, R * rng.uniform(leaf * 0.85, leaf * 1.15),
                      pal_lit if lit + rng.uniform(-0.35, 0.35) > -0.15 else pal_dark))
    for _ in range(n_surf if n_surf is not None else int(2 + rad * 0.5)):
        a = rng.uniform(0, 2 * math.pi)
        q = (right * math.cos(a) + up * math.sin(a)) * R * 0.5 * math.sqrt(rng.random())
        if float(q @ mta.LIGHT2D) < -0.15 * R:
            continue
        d = gravity * 1.2 + q / R * 0.8 + right * rng.uniform(-0.35, 0.35)
        d /= np.linalg.norm(d)
        specs.append((1, 1.0, c + q, d, R * rng.uniform(leaf * 0.7, leaf * 0.95), pal_lit))
    for _, _, p, d, length, kind in sorted(specs, key=lambda s: (s[0], s[1])):
        mta.draw_leaf(win, p, d, length, rng, kind=kind)


def tassel(cv: mta.Canvas, az: float, el: float, rng) -> None:
    """New leaves of a mango tree: copper-red and limp, hanging straight down in a bunch."""
    set_light(az, el)
    up, right = frame(az, el)
    c = to_xy(az, el)
    win = window(cv, [c], L(4.0, el))
    for _ in range(int(rng.integers(4, 7))):
        d = -up + right * rng.uniform(-0.3, 0.3)
        mta.draw_leaf(win, c + right * L(rng.uniform(-0.4, 0.4), el), d, L(rng.uniform(2.4, 3.2), el), rng,
                      kind="bronze")


def bush(cv: mta.Canvas, az: float, rng) -> None:
    """A low round shrub on the floor line."""
    el = rng.uniform(1.0, 2.2)
    rad = rng.uniform(1.6, 2.5)
    lobe(cv, az, el, rad, rng, "bush", hang="up", n_edge=int(rng.integers(3, 6)), n_surf=2, leaf=0.55)


def hang_bunch(cv: mta.Canvas, az: float, el: float, rng, count: int, drop: float, size: float) -> None:
    """A stalk hanging from (az, el) with a bunch of 1 to 4 ripe mangoes at its end."""
    attach = to_xy(az, el)
    end_az, end_el = az + rng.uniform(-0.4, 0.4), el - drop
    end = to_xy(end_az, end_el)
    up, right = frame(end_az, end_el)
    mid = 0.5 * (attach + end) + right * rng.uniform(-0.25, 0.25) * L(drop, el)
    stalk = mta.catmull([attach, mid, end], 12)
    Lm = L(size, end_el)
    win = window(cv, [attach, end], Lm * 2.2)
    sw = max(2.0, L(0.16, end_el) * cv.res)
    win.over(mta.WOOD_OUTLINE, mta.stroke(win.h, win.w, win.px(stalk), sw + 2))
    win.over(mta.BARK_MID, mta.stroke(win.h, win.w, win.px(stalk), sw))
    top = win.px(end[None])[0]
    down_px = np.array([-up[0], up[1]], np.float32)  # canvas y is up, pixels go down
    ang0 = math.degrees(math.atan2(down_px[0], down_px[1]))
    side_px = np.array([down_px[1], -down_px[0]], np.float32)
    spread = [0.0] if count == 1 else list(np.linspace(-1, 1, count))
    for k in spread:
        ang = ang0 + 17.0 * k + rng.uniform(-6, 6)
        Lpx = Lm * rng.uniform(0.9, 1.1) * cv.res
        spr = mta.mango_sprite(rng, Lpx, ang)
        rad = math.radians(ang)
        off = 0.6 * Lpx
        cx = top[0] + math.sin(rad) * off + side_px[0] * k * 0.22 * Lpx
        cy = top[1] + math.cos(rad) * off + side_px[1] * k * 0.22 * Lpx
        ped = np.stack([top, [cx - math.sin(rad) * off * 0.85, cy - math.cos(rad) * off * 0.85]])
        win.over(mta.WOOD_OUTLINE, mta.stroke(win.h, win.w, ped, sw + 1))
        win.paste(spr, cx, cy)


def lying_mango(cv: mta.Canvas, az: float, el: float, size: float, rng) -> None:
    up, right = frame(az, el)
    c = to_xy(az, el)
    win = window(cv, [c], L(size, el) * 1.2)
    down_px = np.array([-up[0], up[1]], np.float32)
    ang = math.degrees(math.atan2(down_px[0], down_px[1])) + rng.choice([-1, 1]) * rng.uniform(70, 100)
    spr = mta.mango_sprite(rng, L(size, el) * cv.res, ang)
    p = win.px(c[None])[0]
    win.paste(spr, p[0], p[1])


def grass(cv: mta.Canvas, az: float, rng, n: int) -> None:
    c = to_xy(az, 1.0)
    win = window(cv, [c], L(3.5, 0))
    for _ in range(n):
        a = az + rng.uniform(-2.5, 2.5)
        h = rng.uniform(1.0, 2.4)
        bend = rng.uniform(-0.8, 0.8)
        pts = np.array([at(a, -0.3, 0, 0), at(a, h * 0.5 - 0.3, bend * 0.3, 0), at(a, h - 0.3, bend, 0)])
        col = GRASS[rng.integers(len(GRASS))]
        win.over(col, mta.stroke(win.h, win.w, win.px(mta.catmull(pts, 8)), max(1.5, L(0.22, 0) * cv.res)))


def carve_7k(win: mta.Canvas, wood: np.ndarray, az: float, el: float) -> None:
    """'7K' in a carved heart on a trunk (window `win`, bark mask `wood`), like initials cut into the bark."""
    size_px = int(L(2.5, el) * win.res)
    img = Image.new("L", (size_px * 2, size_px * 2), 0)
    d = ImageDraw.Draw(img)
    s = size_px
    heart = []
    for t in np.linspace(0, 2 * math.pi, 120):
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        heart.append((s + x * s / 19.0, s - y * s / 19.0 - s * 0.05))
    d.line(heart + [heart[0]], fill=255, width=max(2, s // 14))
    font = None
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, int(s * 0.62))
            break
        except OSError:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=int(s * 0.62))
        except TypeError:
            font = ImageFont.load_default()
    d.text((s, s * 0.98), "7K", fill=255, font=font, anchor="mm")
    m = np.asarray(img, np.float32) / 255.0
    up, right = frame(az, el)
    c = to_xy(az, el)
    p0 = win.px(c[None])[0]
    rx = np.array([right[0], -right[1]], np.float32)  # image x runs to the right
    dy = np.array([-up[0], up[1]], np.float32)  # image y runs down
    M = np.float32([[rx[0], rx[1], s - (rx @ p0)], [dy[0], dy[1], s - (dy @ p0)]])
    cut = cv2.warpAffine(m, M, (win.w, win.h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    M2 = M.copy()
    M2[:, 2] -= 1.5
    lit = cv2.warpAffine(m, M2, (win.w, win.h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    on_bark = np.clip(wood, 0, 1)
    win.over(C(214, 178, 128), np.clip(lit - cut, 0, 1) * 0.9 * on_bark)
    win.over(C(52, 32, 18), cut * 0.92 * on_bark)


# ----------------------------------------------------------------------------- the whole panorama
def paint_arena(seed: int = ARENA_SEED, res: int = ARENA_RES) -> mta.Canvas:
    weights = mta.bmp.VARIETY_WEIGHTS
    mta.bmp.VARIETY_WEIGHTS = ARENA_VARIETY_WEIGHTS
    try:
        return _paint_arena(seed, res)
    finally:
        mta.bmp.VARIETY_WEIGHTS = weights


def _paint_arena(seed: int, res: int) -> mta.Canvas:
    rng = np.random.default_rng(seed)
    cv = mta.Canvas(-EXTENT, EXTENT, -EXTENT, EXTENT, res)

    far_orchard(cv, rng)
    cv.rgba *= FAR_ALPHA

    trees = [20.0 + i * 360.0 / N_TREES + rng.uniform(-5, 5) for i in range(N_TREES)]
    for az0 in trees:
        canopy_mass(cv, az0, rng, n=30, el_lo=27.0, el_hi=74.0, spread=13.0)
    for az0 in trees:  # back layer of the crowns
        for _ in range(14):
            lobe(cv, az0 + rng.normal(0, 12.0), rng.uniform(36.0, 71.0), rng.uniform(5.0, 7.0), rng, "back")
    ends_all = []
    for i, az0 in enumerate(trees):
        ends_all.append(tree_wood(cv, az0, rng, carve_el=7.0 if i == 4 else None))
        if i == 4:
            cv.carved_at = (az0, 7.0)
    for az0 in trees:  # bunches deep in the crown
        for _ in range(3):
            hang_bunch(cv, az0 + rng.normal(0, 11.0), rng.uniform(33.0, 50.0), rng,
                       int(rng.integers(1, 4)), rng.uniform(1.5, 2.6), rng.uniform(1.7, 2.0))
    for ends, az0 in zip(ends_all, trees):  # middle layer: at the ends of limbs and twigs, and around
        for e_az, e_el in ends:
            lobe(cv, e_az, e_el + rng.uniform(-1, 2), rng.uniform(4.4, 5.8), rng, "mid")
        for _ in range(5):
            lobe(cv, az0 + rng.uniform(-22, 22), rng.uniform(28.0, 46.0), rng.uniform(4.2, 5.6), rng, "mid")
    for az0 in trees:  # bunches overhead, for whoever looks up
        for _ in range(3):
            hang_bunch(cv, az0 + rng.uniform(-20, 20), rng.uniform(44.0, 64.0), rng,
                       int(rng.integers(2, 4)), rng.uniform(1.4, 2.4), rng.uniform(1.8, 2.1))
    for az0 in trees:  # ripe bunches below the crowns, at eye height
        for _ in range(6):
            hang_bunch(cv, az0 + rng.uniform(-21, 21), rng.uniform(23.5, 28.0), rng,
                       int(rng.integers(1, 5)), rng.uniform(2.0, 4.2), rng.uniform(1.9, 2.3))
    for az0 in trees:  # front layer along the lower edge of the crowns
        for _ in range(7):
            lobe(cv, az0 + rng.uniform(-22, 22), rng.uniform(26.0, 31.0), rng.uniform(3.4, 4.6), rng, "front")
        tassel(cv, az0 + rng.uniform(-18, 18), rng.uniform(26.0, 30.0), rng)
    az = 0.0
    while az < 360.0:  # leaves around the round opening of sky
        lobe(cv, az, rng.uniform(70.5, 73.5), rng.uniform(3.0, 4.0), rng, "mid", hang="up", n_edge=7, n_surf=2)
        az += rng.uniform(6.0, 9.0)

    az = 0.0
    while az < 360.0:  # shrubs and grass along the floor
        bush(cv, az, rng)
        if rng.random() < 0.6:
            grass(cv, az + rng.uniform(-1, 1), rng, 9)
        az += rng.uniform(2.6, 3.8)
    for az0 in trees:  # a couple of fallen mangoes near each trunk
        for _ in range(int(rng.integers(1, 3))):
            lying_mango(cv, az0 + rng.choice([-1, 1]) * rng.uniform(5.0, 10.0), rng.uniform(0.9, 1.5), 1.6, rng)

    cv.rgba[..., 3] = np.clip(cv.rgba[..., 3], 0, 1)
    cv.rgba *= np.where(cv.rgba[..., 3:4] > FAR_ALPHA + 0.01, CANOPY_ALPHA, 1.0)
    return cv


def sample_dirs(cv: mta.Canvas, ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> np.ndarray:
    """Premultiplied RGBA of the panorama in directions (ux, uy up, uz); nothing below the floor."""
    shape = np.shape(ux)
    ux, uy, uz = (np.ravel(q).astype(np.float32) for q in (ux, uy, uz))
    if len(ux) == 0:
        return np.zeros(tuple(shape) + (4,), np.float32)
    th = np.arccos(np.clip(uy, -1.0, 1.0))
    az = np.arctan2(uz, ux)
    r = 2.0 * np.tan(np.minimum(th, math.radians(94.0)) / 2.0)
    cols = 4096  # cv2.remap wants maps under 32767 on a side
    rows = (len(ux) + cols - 1) // cols
    pad = rows * cols - len(ux)
    mx = np.concatenate([(r * np.cos(az) - cv.x0) * cv.res - 0.5, np.zeros(pad)]).astype(np.float32).reshape(rows, cols)
    my = np.concatenate([(cv.y1 - r * np.sin(az)) * cv.res - 0.5, np.zeros(pad)]).astype(np.float32).reshape(rows, cols)
    samp = cv2.remap(cv.rgba, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    samp = samp.reshape(-1, 4)[:len(ux)] * (uy > -0.02)[:, None]
    return samp.reshape(tuple(shape) + (4,))


def stereo_uv(ux: np.ndarray, uy: np.ndarray, uz: np.ndarray) -> np.ndarray:
    """Texture coordinates of the inner shell in the texture of canvas_to_texture() (directions in the same frame as
    sample_dirs). They stay inside the texture: below the floor they stop at UV_CLAMP_DEG, where it is transparent."""
    th = np.arccos(np.clip(uy, -1.0, 1.0))
    az = np.arctan2(uz, ux)
    r = 2.0 * np.tan(np.minimum(th, math.radians(UV_CLAMP_DEG)) / 2.0)
    u = (r * np.cos(az) + TEX_EXTENT) / (2 * TEX_EXTENT)
    v = (TEX_EXTENT - r * np.sin(az)) / (2 * TEX_EXTENT)
    return np.stack([u, v], -1).astype(np.float32)


def canvas_to_texture(cv: mta.Canvas, size: int = 2048) -> np.ndarray:
    """The canvas as a straight-alpha RGBA texture (alpha = opacity) for the stereo_uv layout: the canvas in the
    middle and a transparent margin around it, out to TEX_EXTENT.

    Transparent texels take the colour of the nearest painted one, so filtering and mipmaps never pull in black."""
    pad = int(round((TEX_EXTENT - EXTENT) * cv.res))
    full = np.pad(cv.rgba, ((pad, pad), (pad, pad), (0, 0)))
    pm = cv2.resize(full, (size, size), interpolation=cv2.INTER_AREA)
    a = np.clip(pm[..., 3], 0, 1)
    col = pm[..., :3] / np.maximum(pm[..., 3:4], 1e-4)
    solid = a > 0.02
    if solid.any() and not solid.all():
        _, (iy, ix) = distance_transform_edt(~solid, return_indices=True)
        col = np.where(solid[..., None], col, col[iy, ix])
    out = np.dstack([np.clip(col, 0, 1) * 255.0, a * 255.0])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
