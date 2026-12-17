"""Paint the Pinocchio gun (option 3, "Nariz de mentiroso"): light varnished wood, a carved puppet face on both
sides, and the texture patches of the new nose, twigs, leaves and mangoes added by build_pinocchio_gun.py.

The casing (the blue paint of the vanilla gun) becomes light wood. The wood grain is computed from each texel's 3D
position, so it runs on across UV seams. The puppet face is drawn side-on in the gun's own frame (x along the
barrel, y up) and laid onto both sides of the gun. It is an original design: round eye, arched brow, rosy cheek,
a smile with a jaw hinge line.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

import mango_tree_art as mta
import pinocchio_geom as pg

C = mta.C
smoothstep = mta.smoothstep

WOOD_BASE, WOOD_LIGHT, WOOD_LINE = C(204, 150, 92), C(230, 180, 120), C(150, 98, 54)
WOOD_JOINT = C(92, 58, 30)
WOOD_SHADE = (0.50, 1.35)  # vanilla luminance / 120 is kept as the paint's shading, within these limits

# face layout in the gun frame of pinocchio_geom.gun_frame (metres from the muzzle_fx bone; x along the bore towards
# the muzzle, y up). The nose comes out of the muzzle cap at y = 0; the cap reaches back to x = -0.09.
FACE_EYE = (-0.135, 0.017)  # on the wood just behind the muzzle cap, under the groove below the carry handle
FACE_EYE_SIZE = 0.046
FACE_BROW_RISE = 0.86  # brow height above the eye, in eye sizes: it sits on the bar under the carry handle
FACE_CHEEK = (-0.121, -0.026)
FACE_MOUTH = ((-0.165, -0.040), (-0.126, -0.060), (-0.084, -0.066), (-0.046, -0.054))  # ends under the nose
FACE_BOUNDS = (-0.26, 0.02, -0.14, 0.17)  # x0, x1, y0, y1 of the face canvas
FACE_RES = 1500.0


# ---- helpers --------------------------------------------------------------------------------------
def _wave_noise(p: np.ndarray, seed: int, scale: float, octaves: int = 3) -> np.ndarray:
    """Cheap smooth 3D noise in [-1, 1] from sums of sine waves in random directions."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(p), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        for _ in range(3):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            f = (2.0 ** o) / scale
            out += amp * np.sin((p @ d) * f * 2 * np.pi + rng.uniform(0, 2 * np.pi)).astype(np.float32)
            tot += amp
        amp *= 0.5
    return out / tot


def wood_color(local: np.ndarray) -> np.ndarray:
    """Light varnished wood at points of the gun frame: rings around the barrel axis, so the grain runs along the gun."""
    n1 = _wave_noise(local, 3, 0.20)
    n2 = _wave_noise(local, 7, 0.045)
    ring = np.hypot(local[:, 1] + 0.05, local[:, 2])
    g = ring / 0.022 + 1.4 * n1 + 0.2 * n2
    f = g - np.floor(g)
    line = 1 - smoothstep(0.035, 0.10, np.minimum(f, 1 - f))
    plank = (np.floor(g).astype(np.int64) % 2).astype(np.float32)
    base = WOOD_BASE * (1 - 0.08 * plank[:, None]) + WOOD_LIGHT * (0.10 * n2[:, None])
    return base * (1 - line[:, None] * 0.8) + WOOD_LINE * line[:, None] * 0.8


def _ellipse(cv, c, ax, thick=-1, ang=0.0):
    m = np.zeros((cv.h, cv.w), np.uint8)
    p = cv.px(np.asarray(c, np.float32)[None])[0]
    cv2.ellipse(m, (int(round(p[0])), int(round(p[1]))), (max(1, int(ax[0] * cv.res)), max(1, int(ax[1] * cv.res))),
                ang, 0, 360, 255, thick, cv2.LINE_AA)
    return m.astype(np.float32) / 255


def puppet_face_canvas() -> mta.Canvas:
    """The carved puppet face, side-on, looking towards the nose (+x)."""
    cv = mta.Canvas(*FACE_BOUNDS, FACE_RES)
    e = np.array(FACE_EYE, np.float32)
    s = FACE_EYE_SIZE
    cv.over(C(250, 248, 240), _ellipse(cv, e, (s * 0.55, s * 0.62)))
    cv.over(C(30, 20, 14), _ellipse(cv, e, (s * 0.55, s * 0.62), thick=max(2, int(s * cv.res * 0.08))))
    pupil = e + np.array([s * 0.18, -s * 0.04])
    cv.over(C(60, 110, 40), _ellipse(cv, pupil, (s * 0.30, s * 0.34)))
    cv.over(C(16, 12, 10), _ellipse(cv, pupil, (s * 0.18, s * 0.21)))
    cv.over(C(255, 255, 255), _ellipse(cv, pupil + np.array([-s * 0.07, s * 0.09]), (s * 0.07, s * 0.07)))
    th = np.linspace(0.15, 0.85, 24) * math.pi
    brow = np.stack([e[0] + s * 0.12 + np.cos(th[::-1]) * s * 0.72, e[1] + s * FACE_BROW_RISE + np.sin(th) * s * 0.25], 1)
    cv.over(C(52, 30, 16), mta.stroke(cv.h, cv.w, cv.px(brow), s * cv.res * 0.16))
    cheek = _ellipse(cv, FACE_CHEEK, (s * 0.46, s * 0.32))
    cv.over(C(232, 96, 96), cv2.GaussianBlur(cheek, (0, 0), s * cv.res * 0.06) * 0.75)
    mouth = mta.catmull(np.array(FACE_MOUTH, np.float32), 12)
    cv.over(C(70, 24, 18), mta.stroke(cv.h, cv.w, cv.px(mouth), s * cv.res * 0.12))
    m0 = mouth[0]
    corner = np.array([m0 + np.array([0.004, 0.006]), m0 + np.array([-0.006, -0.002])])
    cv.over(C(70, 24, 18), mta.stroke(cv.h, cv.w, cv.px(corner), s * cv.res * 0.09))
    hinge = np.array([m0, m0 + np.array([0.0, -s * 0.85])])
    cv.over(C(70, 44, 26), mta.stroke(cv.h, cv.w, cv.px(hinge), s * cv.res * 0.07))
    return cv


def _side_visible(pm: np.ndarray, nm: np.ndarray, mask: np.ndarray, side: float, res: float = 400.0, tol: float = 0.006):
    """Texels in `mask` that face `side` (+1 / -1 along the gun's side axis) and are the outermost surface there."""
    sel = mask & (nm[..., 2] * side > 0.30)
    ys, xs = np.nonzero(sel)
    p = pm[ys, xs]
    ix = np.floor((p[:, 0] + 1.2) * res).astype(np.int64)
    iy = np.floor((p[:, 1] + 0.6) * res).astype(np.int64)
    key = ix * 100000 + iy
    depth = p[:, 2] * side
    order = np.argsort(key, kind="stable")
    k_sorted = key[order]
    starts = np.r_[0, np.nonzero(np.diff(k_sorted))[0] + 1]
    best = np.maximum.reduceat(depth[order], starts)
    best_per = np.repeat(best, np.diff(np.r_[starts, len(order)]))
    top = np.empty_like(depth)
    top[order] = best_per
    keep = depth >= top - tol
    out = np.zeros(mask.shape, bool)
    out[ys[keep], xs[keep]] = True
    return out


# ---- the new pieces' patches ------------------------------------------------------------------------
def _patch_grid(rect):
    x, y, w, h = rect
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    return (u + 0.5) / w, (v + 0.5) / h


def _nose_patch(rect) -> np.ndarray:
    u, v = _patch_grid(rect)
    h, w = u.shape
    s = u * (pg.NOSE_LENGTH + pg.NOSE_TIP_R)  # metres along the nose
    phi = v * 2 * np.pi
    rng = np.random.default_rng(5)
    wob = 0.04 * np.sin(s * 23.0 + 1.3) + 0.025 * np.sin(s * 61.0 + phi * 2)
    g = v * 11.0 + wob * 6 + 0.35 * mta.noise(h, w, 3, 18, rng)
    f = g - np.floor(g)
    line = 1 - smoothstep(0.05, 0.16, np.minimum(f, 1 - f))
    tone = 0.10 * mta.noise(h, w, 4, 30, rng)
    col = WOOD_BASE * (1.0 - 0.06 * (np.floor(g) % 2))[..., None] + WOOD_LIGHT * tone[..., None]
    col = col * (1 - line[..., None] * 0.55) + WOOD_LINE * line[..., None] * 0.55
    # carved joint where the nose leaves the muzzle, and a slightly darker, handled tip
    joint = np.exp(-((s - 0.052) / 0.0035) ** 2)
    col = col * (1 - joint[..., None] * 0.85) + WOOD_JOINT * joint[..., None] * 0.85
    tip = smoothstep(pg.NOSE_LENGTH - 0.09, pg.NOSE_LENGTH + 0.01, s)
    return col * (1 - 0.18 * tip[..., None])


def _mango_patch(rect, ripe: bool) -> np.ndarray:
    u, v = _patch_grid(rect)
    h, w = u.shape
    rng = np.random.default_rng(17 if ripe else 23)
    if ripe:
        top, mid, low, blush_c = C(150, 160, 44), C(250, 176, 44), C(242, 124, 32), C(214, 52, 40)
    else:
        top, mid, low, blush_c = C(128, 160, 50), C(236, 196, 58), C(246, 156, 44), C(228, 92, 44)
    t1 = smoothstep(0.0, 0.42, v)[..., None]
    t2 = smoothstep(0.45, 1.0, v)[..., None]
    col = top * (1 - t1) + mid * t1
    col = col * (1 - t2) + low * t2
    around = 0.5 + 0.5 * np.cos(2 * np.pi * (u - (0.18 if ripe else 0.62)))
    blush = smoothstep(0.35, 1.0, around) * smoothstep(0.15, 0.55, v) * (0.85 if ripe else 0.45)
    blush = blush * (0.8 + 0.4 * mta.noise(h, w, 4, 8, rng))
    col = col * (1 - blush[..., None]) + blush_c * blush[..., None]
    dots = np.zeros((h, w), np.uint8)
    for _ in range(int(h * w / 140)):
        cx, cy = int(rng.uniform(0, w)), int(rng.uniform(h * 0.08, h * 0.97))
        cv2.circle(dots, (cx, cy), 1, 255, -1, cv2.LINE_AA)
    d = cv2.GaussianBlur(dots.astype(np.float32) / 255, (0, 0), 0.7) * 0.6
    col = col * (1 - d[..., None]) + C(255, 226, 150) * d[..., None]
    scar = 1 - smoothstep(0.03, 0.07, v)
    return col * (1 - scar[..., None] * 0.7) + C(96, 74, 30) * scar[..., None] * 0.7


def _leaf_patch(rect) -> np.ndarray:
    u, v = _patch_grid(rect)
    a = u  # base -> tip
    b = (v - 0.5) * 2  # -1 .. 1 across, midrib at 0
    dark, lit, shine, rib = C(24, 82, 34), C(58, 136, 50), C(132, 190, 96), C(170, 206, 116)
    side = smoothstep(-0.05, 0.05, b)[..., None]
    col = dark + (lit - dark) * (0.35 + 0.65 * side)
    edge = smoothstep(0.55, 1.0, np.abs(b))[..., None]
    col = col * (1 - 0.35 * edge)
    sh = np.exp(-((b - 0.45) ** 2) / 0.03) * smoothstep(0.1, 0.3, a) * (1 - smoothstep(0.7, 0.95, a))
    col = col + (shine - col) * (sh * 0.35)[..., None]
    width = 0.06 * (1 - 0.7 * a)
    mid = 1 - smoothstep(width * 0.5, width, np.abs(b))
    veins = np.zeros_like(a)
    for k in np.linspace(0.12, 0.86, 8):
        d = (a - k) - 0.22 * np.abs(b)
        veins = np.maximum(veins, (1 - smoothstep(0.006, 0.014, np.abs(d))) * smoothstep(0.08, 0.2, np.abs(b)) * (1 - smoothstep(0.8, 0.98, np.abs(b))))
    col = col * (1 - veins[..., None] * 0.4) + rib * veins[..., None] * 0.4
    return col * (1 - mid[..., None]) + rib * mid[..., None]


def _bark_patch(rect) -> np.ndarray:
    u, v = _patch_grid(rect)
    h, w = u.shape
    rng = np.random.default_rng(29)
    streak = mta.noise(h, w, 10, 3, rng)
    twig = C(104, 74, 46) * (0.8 + 0.35 * streak)[..., None]
    stalk = C(108, 104, 44) * (0.85 + 0.25 * streak)[..., None]  # green-brown mango stalk
    k = smoothstep(0.56, 0.60, u)[..., None]
    col = twig * (1 - k) + stalk * k
    lines = 1 - smoothstep(0.0, 0.06, np.abs(np.sin(v * np.pi * 7 + streak * 2)))
    return col * (1 - 0.25 * lines[..., None])


def paint_patches(out: np.ndarray, alpha: np.ndarray, pad: int = 4) -> None:
    """Paint the texture patches of the new pieces (out: float RGB 0..255, alpha: metalness, set to 0 there)."""
    patches = {
        "nose": _nose_patch(pg.NOSE_RECT),
        "mango1": _mango_patch(pg.MANGO_RECTS[0], ripe=True),
        "mango2": _mango_patch(pg.MANGO_RECTS[1], ripe=False),
        "leaf": _leaf_patch(pg.LEAF_RECT),
        "bark": _bark_patch(pg.BARK_RECT),
    }
    for name, col in patches.items():
        x, y, w, h = pg.PATCH_RECTS[name]
        big = cv2.copyMakeBorder(col.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        out[y - pad : y + h + pad, x - pad : x + w + pad] = np.clip(big * 255.0, 0, 255)
        alpha[y - pad : y + h + pad, x - pad : x + w + pad] = 0


def patch_mask(size: int = pg.TEX_SIZE, pad: int = 4) -> np.ndarray:
    """Texels of the new pieces' patches (with their padding) in a size x size map of the gun."""
    k = size / pg.TEX_SIZE
    m = np.zeros((size, size), bool)
    for x, y, w, h in pg.PATCH_RECTS.values():
        m[int((y - pad) * k) : int(np.ceil((y + h + pad) * k)), int((x - pad) * k) : int(np.ceil((x + w + pad) * k))] = True
    return m


# ---- the whole gun texture --------------------------------------------------------------------------
def paint_gun(base: np.ndarray, lum: np.ndarray, alpha: np.ndarray, casing: np.ndarray, g: dict, pos_map: np.ndarray,
              nrm_map: np.ndarray, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paint the Pinocchio gun over `base`.

    base: colour to paint over (float RGB 0..255), lum: luminance of the vanilla colour (its painted shading),
    alpha: the colour texture's alpha (metalness), casing: texels of the vanilla blue paint, pos_map / nrm_map:
    bind-pose position and normal of every texel (glTF), covered: texels that lie on a UV island.
    Returns the new colour and alpha.
    """
    out = base.astype(np.float32).copy()
    alpha = alpha.copy()
    origin, rot = pg.gun_frame(g)
    lp = (pos_map - origin) @ rot.T
    ln = nrm_map @ rot.T
    shade = np.clip(lum / 120.0, *WOOD_SHADE)

    wood_px = casing & covered
    out[wood_px] = np.clip(wood_color(lp[wood_px].astype(np.float64)) * 255.0 * shade[wood_px][:, None], 0, 255)
    loose = casing & ~covered  # casing paint outside every UV island (padding): plain wood colour
    out[loose] = WOOD_BASE * 255.0 * shade[loose][:, None]
    alpha[casing] = 0

    face = puppet_face_canvas()
    for side in (1.0, -1.0):
        vis = _side_visible(lp, ln, covered, side)
        ys, xs = np.nonzero(vis)
        p = lp[ys, xs]
        rgba = mta.sample_canvas(face, p[:, 0], p[:, 1])
        a = rgba[:, 3:4]
        s = (1.0 + (shade[ys, xs] - 1.0) * 0.6)[:, None]
        out[ys, xs] = np.clip(rgba[:, :3] * 255.0 * s + out[ys, xs] * (1 - a), 0, 255)
        alpha[ys[a[:, 0] > 0.5], xs[a[:, 0] > 0.5]] = 0

    paint_patches(out, alpha)
    return out, alpha


def neutral_material_maps(ao: np.ndarray | None, nrm: np.ndarray | None, casing: np.ndarray):
    """The gun's AO and normal maps (RGBA uint8) with the new pieces' patches made plain: no baked shadow and a
    flat normal. The normal map's alpha there takes the casing's typical value, as the new pieces are painted wood
    and fruit like the casing. Either map may be None (then None comes back)."""
    if ao is not None:
        ao = ao.copy()
        ao[patch_mask(ao.shape[0]), :3] = 235
    if nrm is not None:
        nrm = nrm.copy()
        m = patch_mask(nrm.shape[0])
        nrm[m, :3] = (128, 128, 255)
        cas = cv2.resize(casing.astype(np.uint8), nrm.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        if nrm.shape[2] == 4 and cas.any():
            nrm[m, 3] = int(np.median(nrm[cas, 3]))
    return ao, nrm
