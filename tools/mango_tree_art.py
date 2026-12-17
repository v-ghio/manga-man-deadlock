"""Outfit A, "Uma mangueira so": the friend's rotten mango tree painted on Kelvin's outfit.

One old mango tree: the trunk climbs one trouser leg, bleached white by rot in places, with bracket fungi
(orelha-de-pau), branches spread over the chest and the back, a few leaves and a few mangoes, one of them rotten
with flies around it.

The art is drawn flat, in world units, for a front view and a back view of the bind pose (x = model x minus
TREE_CENTER_X for the front, mirrored for the back; y = height in glTF metres). build_outfit_textures.py projects
it onto the green fabric of the outfit textures through each texel's 3D position.

The first half of this file is the drawing kit: everything is drawn on a premultiplied RGBA Canvas, x right,
y up: rotten bark branches, bracket fungi, mango leaves, hanging mangoes (one rotten, with flies).
"""

import math
import os
import sys

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mango_print as bmp  # noqa: E402

smoothstep = bmp.smoothstep


def C(*v):
    return np.array(v, np.float32) / 255.0


BARK_DARK, BARK_MID, BARK_LIGHT = C(58, 40, 28), C(96, 70, 50), C(138, 108, 80)
BARK_LINE, WOOD_OUTLINE = C(36, 24, 16), C(26, 16, 9)
ROT_WHITE, ROT_CREAM, ROT_RIM, ROT_SPECK = C(238, 236, 224), C(214, 208, 186), C(122, 104, 82), C(96, 88, 70)
FUNGUS_TOP, FUNGUS_RING, FUNGUS_RIM, FUNGUS_UNDER = C(236, 224, 196), C(190, 160, 116), C(250, 246, 234), C(150, 120, 90)
LEAF = {  # dark half, lit half, shine, midrib, outline
    "green": (C(16, 58, 26), C(40, 104, 40), C(118, 176, 88), C(156, 196, 104), C(8, 30, 12)),
    "young": (C(104, 36, 30), C(160, 74, 50), C(222, 146, 106), C(226, 160, 120), C(52, 14, 10)),
    "sick": (C(120, 108, 34), C(178, 160, 64), C(226, 214, 130), C(214, 200, 120), C(62, 48, 14)),
}
SHADOW = C(8, 18, 6)
LIGHT2D = np.array([-0.6, 0.8], np.float32)  # light from the top-left


class Canvas:
    """Premultiplied RGBA canvas over a world-space rectangle (x right, y up), `res` pixels per unit."""

    def __init__(self, x0, x1, y0, y1, res):
        self.x0, self.x1, self.y0, self.y1, self.res = x0, x1, y0, y1, res
        self.w = int(round((x1 - x0) * res))
        self.h = int(round((y1 - y0) * res))
        self.rgba = np.zeros((self.h, self.w, 4), np.float32)

    def blank_like(self):
        return Canvas(self.x0, self.x1, self.y0, self.y1, self.res)

    def px(self, pts):
        p = np.asarray(pts, np.float32).reshape(-1, 2)
        return np.stack([(p[:, 0] - self.x0) * self.res, (self.y1 - p[:, 1]) * self.res], 1)

    def world(self, pxy):
        return np.array([self.x0 + pxy[0] / self.res, self.y1 - pxy[1] / self.res], np.float32)

    def world_grid(self):
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        return self.x0 + (xx + 0.5) / self.res, self.y1 - (yy + 0.5) / self.res

    def over(self, color, alpha):
        a = np.clip(alpha, 0, 1)
        a3 = a[..., None]
        self.rgba[..., :3] = np.asarray(color, np.float32) * a3 + self.rgba[..., :3] * (1 - a3)
        self.rgba[..., 3] = a + self.rgba[..., 3] * (1 - a)

    def paste(self, spr, cx, cy):
        """Composite a premultiplied sprite centred at canvas pixel (cx, cy)."""
        h, w = spr.shape[:2]
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(self.w, x0 + w), min(self.h, y0 + h)
        if xa >= xb or ya >= yb:
            return
        s = spr[ya - y0:yb - y0, xa - x0:xb - x0]
        d = self.rgba[ya:yb, xa:xb]
        d[:] = s + d * (1 - s[..., 3:4])

    def merge(self, layer, shadow=(0.005, 0.009, 0.004, 0.38)):
        """Composite another canvas on top, with a soft drop shadow (dx, dy, blur in world units, alpha)."""
        if shadow:
            dx, dy, blur, alpha = shadow
            a = layer.rgba[..., 3]
            m = np.float32([[1, 0, dx * self.res], [0, 1, dy * self.res]])
            sh = cv2.GaussianBlur(cv2.warpAffine(a, m, (self.w, self.h)), (0, 0), max(0.5, blur * self.res))
            self.over(SHADOW, sh * alpha)
        self.rgba = layer.rgba + self.rgba * (1 - layer.rgba[..., 3:4])


def _fx(pts):
    return np.round(np.asarray(pts) * 16).astype(np.int32).reshape(-1, 1, 2)


def fill(h, w, pts):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [_fx(pts)], 255, cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255


def stroke(h, w, pts, width, closed=False):
    m = np.zeros((h, w), np.uint8)
    cv2.polylines(m, [_fx(pts)], closed, 255, max(1, int(round(width))), cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255


def noise(h, w, cells_y, cells_x, rng):
    g = rng.random((max(2, int(cells_y)), max(2, int(cells_x)))).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def catmull(points, n_per=28):
    p = np.asarray(points, np.float32)
    p = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        t = np.linspace(0, 1, n_per, endpoint=False)[:, None]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(p[-2][None])
    return np.vstack(out)


class Branch:
    def __init__(self, ctrl, r0, r1, rng, lumpy=0.12):
        self.pts = catmull(ctrl)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        u = self.s / max(self.length, 1e-6)
        bumps = 1 + lumpy * np.sin(u * rng.uniform(9, 14) + rng.uniform(0, 6)) * np.sin(u * 3.1 + 1)
        self.r = (r0 + (r1 - r0) * u ** 0.85) * bumps
        tan = np.gradient(self.pts, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
        self.tan = tan
        n = np.stack([-tan[:, 1], tan[:, 0]], 1)
        n[(n @ LIGHT2D) < 0] *= -1
        self.n_light = n  # side normal pointing toward the light

    def poly(self, offset=0.0, scale=1.0):
        c = self.pts + self.n_light * (self.r * offset)[:, None]
        rr = (self.r * scale)[:, None]
        tip = c[-1] + self.tan[-1] * self.r[-1] * scale * 0.9
        return np.vstack([c + self.n_light * rr, tip[None], (c - self.n_light * rr)[::-1]])

    def at(self, u):
        i = int(np.clip(u, 0, 1) * (len(self.pts) - 1))
        return self.pts[i], self.tan[i], self.r[i], self.n_light[i]


def rot_mask(cv, region, rng, amount, bias_y=None, bias=0.0):
    """White-rot coverage over `region` (fraction `amount`), optionally creeping up from height `bias_y`."""
    h, w = cv.h, cv.w
    k = cv.res / 580.0
    n = (0.58 * noise(h, w, h / (60 * k), w / (60 * k), rng) + 0.28 * noise(h, w, h / (22 * k), w / (22 * k), rng)
         + 0.14 * noise(h, w, h / (8 * k), w / (8 * k), rng))
    if bias_y is not None and bias > 0:
        _, wy = cv.world_grid()
        n = n + bias * (1 - smoothstep(bias_y, bias_y + 0.55, wy))
    inside = region > 0.5
    if not inside.any() or amount <= 0:
        z = np.zeros((h, w), np.float32)
        return z, z, z
    thr = float(np.quantile(n[inside], 1.0 - amount))
    patch = smoothstep(thr, thr + 0.035, n) * region
    rim = np.clip(smoothstep(thr - 0.03, thr, n) * region - patch, 0, 1)
    return patch, rim, (n - thr)


def apply_rot(cv, col, patch, rim, depth, lines, rng):
    """White rot: the bark bleaches to a chalky cream-white (its plates still showing), tan rim, dark specks."""
    col = col * (1 - rim[..., None] * 0.75) + ROT_RIM * rim[..., None] * 0.75
    tone = np.clip(depth * 6, 0, 1)[..., None]
    target = ROT_CREAM + (ROT_WHITE - ROT_CREAM) * tone
    lum = col.mean(-1, keepdims=True)
    bleached = target * (0.80 + 0.35 * (lum - 0.35))
    col = col * (1 - patch[..., None]) + bleached * patch[..., None]
    faint = lines * patch * 0.55
    col = col * (1 - faint[..., None]) + ROT_RIM * faint[..., None]
    sp = np.zeros(patch.shape, np.uint8)
    ys, xs = np.nonzero(patch > 0.7)
    if len(ys):
        for i in rng.choice(len(ys), size=min(len(ys), len(ys) // 900 + 1), replace=False):
            cv2.circle(sp, (int(xs[i]), int(ys[i])), max(1, int(rng.uniform(1, 2.4) * cv.res / 580 + 0.5)), 255, -1, cv2.LINE_AA)
    spm = sp.astype(np.float32) / 255 * patch * 0.7
    return col * (1 - spm[..., None]) + ROT_SPECK * spm[..., None]


def draw_wood(cv, branches, rng, rot=0.30, outline_px=4.0, line_scale=1.0, rot_bias_y=None, rot_bias=0.0):
    """Bark-covered branch system: one outline for the union, cel shading, fissures, knots, white rot."""
    h, w = cv.h, cv.w
    union = np.zeros((h, w), np.float32)
    col = np.zeros((h, w, 3), np.float32)
    for b in sorted(branches, key=lambda b: -b.r.max()):
        m = fill(h, w, cv.px(b.poly()))
        mid = fill(h, w, cv.px(b.poly(0.16, 0.74)))
        lit = fill(h, w, cv.px(b.poly(0.52, 0.28)))
        layer = BARK_DARK * m[..., None]
        layer = layer * (1 - mid[..., None]) + BARK_MID * mid[..., None]
        layer = layer * (1 - lit[..., None]) + BARK_LIGHT * lit[..., None]
        col = col * (1 - m[..., None]) + layer
        union = np.maximum(union, m)
    lines = np.zeros((h, w), np.float32)
    for b in branches:
        rpx = float(b.r.mean() * cv.res)
        for _ in range(int(3 + rpx / 9)):
            t = rng.uniform(-0.78, 0.78)
            a = rng.uniform(0.0, 0.7)
            e = min(1.0, a + rng.uniform(0.25, 0.6))
            i0, i1 = int(a * (len(b.pts) - 1)), int(e * (len(b.pts) - 1))
            if i1 - i0 < 3:
                continue
            k = np.arange(i0, i1)
            wob = 0.07 * np.sin(k * rng.uniform(0.15, 0.35) + rng.uniform(0, 6))
            p = b.pts[k] + b.n_light[k] * (b.r[k] * (t + wob))[:, None]
            lines = np.maximum(lines, stroke(h, w, cv.px(p), max(1.5, rpx * 0.055) * line_scale))
        for _ in range(int(1 + b.length * 6)):
            p0, tan, r, n = b.at(rng.uniform(0.05, 0.95))
            q = np.array([p0 + n * r * tt + tan * r * 0.12 * math.sin(tt * 3) for tt in np.linspace(-0.45, 0.45, 9)])
            lines = np.maximum(lines, stroke(h, w, cv.px(q), max(1.2, rpx * 0.04) * line_scale))
        if rpx > 40:
            for _ in range(int(1 + b.length * 2.5)):
                p0, tan, r, n = b.at(rng.uniform(0.15, 0.85))
                c = cv.px(p0 + n * r * rng.uniform(-0.35, 0.35))[0]
                ang = math.degrees(math.atan2(-tan[1], tan[0]))
                ax = (int(r * cv.res * 0.16), int(r * cv.res * 0.26))
                km = np.zeros((h, w), np.uint8)
                cv2.ellipse(km, (int(c[0]), int(c[1])), ax, ang + 90, 0, 360, 255, max(2, int(rpx * 0.06)), cv2.LINE_AA)
                lines = np.maximum(lines, km.astype(np.float32) / 255)
                kc = np.zeros((h, w), np.uint8)
                cv2.ellipse(kc, (int(c[0]), int(c[1])), (max(1, ax[0] // 2), max(1, ax[1] // 2)), ang + 90, 0, 360, 255, -1, cv2.LINE_AA)
                kk = kc[..., None] / 255.0 * 0.7
                col = col * (1 - kk) + BARK_LINE * kk
    lines *= union
    col = col * (1 - lines[..., None] * 0.9) + BARK_LINE * lines[..., None] * 0.9
    patch, rim, depth = rot_mask(cv, union, rng, rot, rot_bias_y, rot_bias)
    col = apply_rot(cv, col, patch, rim, depth, lines, rng)
    k = max(1, int(round(outline_px / 2)))
    edge = cv2.morphologyEx((union > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    edge = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 0.7)
    cv.over(col, union)
    cv.over(WOOD_OUTLINE, np.clip(edge, 0, 1))
    return union


def bark_fill(cv, region, rng, rot=0.28, ground_y=0.5, plate=0.055, stretch=3.2, rot_bias=0.35):
    """Fill `region` with old mango-tree bark: stretched plates split by dark fissures, white rot creeping up."""
    h, w = cv.h, cv.w
    wx, wy = cv.world_grid()
    area = (cv.x1 - cv.x0) * (cv.y1 - cv.y0)
    n_pts = int(area / (plate * plate * stretch) * 1.1)
    pts = np.stack([rng.uniform(cv.x0, cv.x1, n_pts), rng.uniform(cv.y0, cv.y1, n_pts) / stretch], 1)
    wobble = 0.012 * np.sin(wy * 19.0) + 0.007 * np.sin(wy * 41.0 + 1.3)
    q = np.stack([(wx + wobble).ravel(), (wy / stretch).ravel()], 1)
    d, idx = cKDTree(pts).query(q, k=2)
    d1, d2 = d[:, 0].reshape(h, w), d[:, 1].reshape(h, w)
    cell = idx[:, 0].reshape(h, w)
    gap = (d2 - d1) * cv.res  # ~pixels to the plate border
    tone = rng.random(n_pts).astype(np.float32)[cell]
    lit = np.clip(0.5 - (wx - pts[cell][..., 0]) / plate * 0.9, 0, 1)  # plate side facing the light
    t = 0.45 * tone + 0.35 * lit + 0.20 * noise(h, w, h / 30, w / 10, rng)
    band = np.digitize(t, [0.40, 0.62])
    col = np.stack([BARK_DARK, BARK_MID, BARK_LIGHT])[band]
    fiss_w = 2.4 * cv.res / 580
    fiss = 1 - smoothstep(fiss_w * 0.6, fiss_w * 1.4, gap)
    edge_dark = (1 - smoothstep(fiss_w, fiss_w * 3.5, gap)) * 0.45
    col = col * (1 - edge_dark[..., None]) + BARK_LINE * edge_dark[..., None]
    col = col * (1 - fiss[..., None]) + WOOD_OUTLINE * fiss[..., None]
    lines = np.clip(fiss + edge_dark, 0, 1)
    patch, rim, depth = rot_mask(cv, region, rng, rot, ground_y, rot_bias)
    col = apply_rot(cv, col, patch, rim, depth, lines, rng)
    cv.over(col, region)
    return patch


def draw_bracket(cv, pos, width, rng, shelves=3, side=1.0):
    """Stack of bracket fungi (orelha-de-pau) sticking out of the bark: thick shelves with growth rings."""
    h, w = cv.h, cv.w
    pos = np.asarray(pos, np.float32)
    th = np.linspace(math.pi, 2 * math.pi, 64)
    for k in range(shelves):
        a = 0.5 * width * (1 - 0.2 * k)
        b = a * rng.uniform(0.52, 0.60)
        thick = 0.30 * b
        c = pos + np.array([side * 0.20 * width * k + rng.uniform(-0.04, 0.04) * width, -1.05 * b * k], np.float32)
        top = np.stack([np.linspace(c[0] + a, c[0] - a, 24), c[1] + 0.10 * b * np.sin(np.linspace(0, math.pi, 24))], 1)
        lower = np.stack([c[0] + a * np.cos(th), c[1] + b * np.sin(th)], 1)
        shape = np.vstack([lower, top])
        under = np.vstack([lower + np.array([0, -thick]), top[::-1][:1], lower[::-1][:1]])
        mu = fill(h, w, cv.px(np.vstack([lower + np.array([0, -thick]), lower[::-1]])))
        cv.over(FUNGUS_UNDER, mu)
        m = fill(h, w, cv.px(shape))
        yy = np.linspace(0, 1, 2)
        cv.over(FUNGUS_TOP, m)
        lw = max(1.5, a * cv.res * 0.045)
        for f in (0.34, 0.58, 0.80):
            arc = np.stack([c[0] + a * f * np.cos(th[6:-6]), c[1] + b * f * np.sin(th[6:-6])], 1)
            cv.over(FUNGUS_RING, stroke(h, w, cv.px(arc), lw) * m)
        rim = np.stack([c[0] + a * 0.93 * np.cos(th[3:-3]), c[1] + b * 0.92 * np.sin(th[3:-3])], 1)
        cv.over(FUNGUS_RIM, stroke(h, w, cv.px(rim), lw * 1.3) * m)
        both = np.clip(m + mu, 0, 1)
        k2 = max(1, int(round(max(1.6, a * cv.res * 0.05) / 2)))
        edge = cv2.morphologyEx((both > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k2 + 1, 2 * k2 + 1)))
        cv.over(WOOD_OUTLINE, cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 0.7))
        seam = np.stack([c[0] + a * np.cos(th[2:-2]), c[1] + b * np.sin(th[2:-2])], 1)
        cv.over(WOOD_OUTLINE, stroke(h, w, cv.px(seam), max(1.2, lw * 0.7)) * 0.8)


def leaf_shape(length, width, curl, n=80):
    s = np.linspace(0, 1, n)
    half = 0.5 * width * np.clip(np.sin(np.pi * np.clip(s, 0, 1) ** 0.72), 0, 1) ** 0.75 * (1 - 0.12 * s)
    mid = curl * s ** 2
    return np.vstack([np.stack([s * length, mid + half], 1), np.stack([s * length, mid - half], 1)[::-1]]), s, mid, half


def draw_leaf(cv, base, direction, length, rng, kind="green", mildew=False):
    """One mango leaf: long, lanceolate and pointed, pale midrib, parallel side veins, glossy."""
    dark, lightc, shine, ribc, line = LEAF[kind]
    d = np.asarray(direction, np.float32)
    d /= np.linalg.norm(d) + 1e-9
    nrm = np.array([-d[1], d[0]], np.float32)
    width = length * rng.uniform(0.28, 0.33)
    curl = rng.uniform(-0.10, 0.10) * length
    shape, s, mid, half = leaf_shape(length, width, curl)
    pet = 0.07 * length
    base = np.asarray(base, np.float32)
    to_w = lambda q: base + d * (q[:, :1] + pet) + nrm * q[:, 1:2]
    pts = cv.px(to_w(shape))
    x0, y0 = np.floor(pts.min(0)).astype(int) - 6
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 6
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(cv.w, x1), min(cv.h, y1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return
    hh, ww = y1 - y0, x1 - x0
    off = np.array([x0, y0], np.float32)
    m = fill(hh, ww, pts - off)
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    bpx = cv.px(base[None])[0] - off
    dpx, npx = np.array([d[0], -d[1]]), np.array([nrm[0], -nrm[1]])
    rel_s = ((xx - bpx[0]) * dpx[0] + (yy - bpx[1]) * dpx[1]) / cv.res - pet
    rel_n = ((xx - bpx[0]) * npx[0] + (yy - bpx[1]) * npx[1]) / cv.res
    ss = np.clip(rel_s / length, 0, 1)
    across = rel_n - curl * ss ** 2
    lit_side = 1.0 if (nrm @ LIGHT2D) > 0 else -1.0
    side = smoothstep(-0.0015, 0.0015, across * lit_side)
    col = dark + (lightc - dark) * side[..., None]
    halfw = 0.5 * width * np.clip(np.sin(np.pi * ss ** 0.72), 0, 1) ** 0.75 + 1e-4
    sh = np.exp(-((across * lit_side / halfw - 0.45) ** 2) / 0.02) * smoothstep(0.12, 0.3, ss) * (1 - smoothstep(0.7, 0.9, ss))
    col = col + (shine - col) * (sh * 0.40)[..., None]
    sub = cv.rgba[y0:y1, x0:x1]

    def put(colr, mm):
        a = np.clip(mm, 0, 1)[..., None]
        sub[..., :3] = colr * a + sub[..., :3] * (1 - a)
        sub[..., 3] = a[..., 0] + sub[..., 3] * (1 - a[..., 0])

    put(col, m)
    lw = max(1.0, length * cv.res * 0.016)
    veins = np.zeros((hh, ww), np.float32)
    for f in np.linspace(0.16, 0.84, 7):
        i = int(f * (len(s) - 1))
        for sg in (-1, 1):
            p0 = np.array([[s[i] * length, mid[i]]])
            p1 = np.array([[s[i] * length + 0.66 * half[i], mid[i] + sg * half[i] * 0.82]])
            veins = np.maximum(veins, stroke(hh, ww, cv.px(to_w(np.vstack([p0, p1]))) - off, max(1.0, lw * 0.55)))
    put(ribc, veins * m * 0.45)
    rib = to_w(np.stack([s[:72] * length, mid[:72]], 1))
    put(ribc, stroke(hh, ww, cv.px(rib) - off, lw) * m)
    put(line, stroke(hh, ww, cv.px(np.stack([base, base + d * pet * 1.1])) - off, lw * 1.7))
    if kind == "sick":
        put(C(110, 70, 30), smoothstep(0.72, 0.8, ss) * m)
    if mildew:
        dots = np.zeros((hh, ww), np.uint8)
        ys, xs = np.nonzero(m > 0.8)
        for i in rng.choice(len(ys), size=min(len(ys), 5), replace=False):
            cv2.circle(dots, (int(xs[i]), int(ys[i])), max(2, int(length * cv.res * rng.uniform(0.04, 0.07))), 255, -1, cv2.LINE_AA)
        dm = cv2.GaussianBlur(dots.astype(np.float32) / 255, (0, 0), max(1.0, length * cv.res * 0.02)) * m
        put(C(232, 236, 224), np.clip(dm * 1.3, 0, 0.85))
    put(line, stroke(hh, ww, pts - off, max(1.4, length * cv.res * 0.022), closed=True))


def leaves_on(cv, br, rng, count, length=(0.10, 0.14), young=0.2, sick=0.1, mildew=0.15, start=0.35, droop=0.5):
    """Alternate leaves along the end of a twig, drooping, plus one at the tip (never a fan from one point)."""
    def kind():
        r = rng.random()
        return "young" if r < young else ("sick" if r < young + sick else "green")

    for i, u in enumerate(np.linspace(start, 0.94, count)):
        p, tan, r, n = br.at(u)
        side = 1 if i % 2 == 0 else -1
        ang = math.radians(rng.uniform(34, 56)) * side
        c, s = math.cos(ang), math.sin(ang)
        d = np.array([tan[0] * c - tan[1] * s, tan[0] * s + tan[1] * c], np.float32)
        k = kind()
        d = d + np.array([0, -1.0], np.float32) * (droop * (1.8 if k == "young" else 1.0))
        draw_leaf(cv, p, d, rng.uniform(*length), rng, kind=k, mildew=rng.random() < mildew)
    p, tan, r, n = br.at(1.0)
    draw_leaf(cv, p, tan + np.array([0, -0.3]), rng.uniform(*length), rng, kind=kind())


def rotten_overlay(spr, rng):
    """Anthracnose spots, a brown bruise and fuzzy white mould on a mango sprite (premultiplied)."""
    a = spr[..., 3]
    hh, ww = a.shape
    body = cv2.erode((a > 0.95).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    ys, xs = np.nonzero(body)
    if not len(ys):
        return spr
    cy0, cx0 = ys.mean(), xs.mean()
    L = float(ys.max() - ys.min())
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    bc = (cx0 + rng.uniform(-0.1, 0.1) * L, cy0 + rng.uniform(0.08, 0.2) * L)
    bruise = np.clip(1.2 - np.hypot(xx - bc[0], (yy - bc[1]) * 0.9) / (0.30 * L) - 0.35 * noise(hh, ww, 6, 6, rng), 0, 1)
    bruise = smoothstep(0.15, 0.35, bruise) * body
    spots = np.zeros((hh, ww), np.float32)
    for _ in range(7):
        i = rng.integers(len(ys))
        r = rng.uniform(0.04, 0.09) * L
        spots = np.maximum(spots, 1 - smoothstep(r * 0.7, r, np.hypot(xx - xs[i], yy - ys[i])))
    spots *= body
    col = spr[..., :3]
    col = col * (1 - bruise[..., None] * 0.9) + C(84, 52, 24) * a[..., None] * bruise[..., None] * 0.9
    col = col * (1 - spots[..., None]) + C(34, 22, 14) * a[..., None] * spots[..., None]
    mold = np.clip(1 - np.hypot(xx - bc[0], yy - bc[1]) / (0.13 * L) - 0.4 * noise(hh, ww, 9, 9, rng), 0, 1)
    mold = cv2.GaussianBlur(smoothstep(0.05, 0.35, mold), (0, 0), max(1.0, 0.012 * L)) * body
    col = col * (1 - mold[..., None]) + ROT_WHITE * a[..., None] * mold[..., None]
    spr = spr.copy()
    spr[..., :3] = col
    return spr


def mango_sprite(rng, length_px, angle=0.0, rotten=False):
    layers, size = bmp.draw_whole_mango(rng, length_px, 0.0)
    spr = bmp.render_sprite(layers, size, angle)
    return rotten_overlay(spr, rng) if rotten else spr


def draw_fly(cv, pos, size, rng):
    """Tiny cartoon fly with a dotted flight trail."""
    h, w = cv.h, cv.w
    p = cv.px(np.asarray(pos)[None])[0]
    sz = size * cv.res
    ang = rng.uniform(0, 2 * math.pi)
    tm = np.zeros((h, w), np.float32)
    for t in np.linspace(0.15, 1.0, 5):
        r = sz * (1.3 + 2.6 * t)
        q = p + np.array([math.cos(ang + 2.2 * t) * r, math.sin(ang + 2.2 * t) * r])
        tm = np.maximum(tm, stroke(h, w, np.stack([q, q + 0.3]), max(1.5, sz * 0.2)))
    cv.over(C(24, 24, 18), tm * 0.8)
    wm = np.zeros((h, w), np.uint8)
    for sgn in (-1, 1):
        cv2.ellipse(wm, (int(p[0] + sgn * sz * 0.35), int(p[1] - sz * 0.35)), (max(1, int(sz * 0.42)), max(1, int(sz * 0.26))), sgn * 35, 0, 360, 255, -1, cv2.LINE_AA)
    cv.over(C(214, 228, 236), wm.astype(np.float32) / 255 * 0.85)
    bm = np.zeros((h, w), np.uint8)
    cv2.ellipse(bm, (int(p[0]), int(p[1])), (max(1, int(sz * 0.28)), max(1, int(sz * 0.42))), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.circle(bm, (int(p[0]), int(p[1] - sz * 0.45)), max(1, int(sz * 0.2)), 255, -1, cv2.LINE_AA)
    cv.over(C(22, 22, 20), bm.astype(np.float32) / 255)


def hang_mangoes(cv, attach, rng, count=2, length=0.12, drop=0.10, rotten_one=False, flies=0):
    """A stalk hanging from `attach` with a little bunch of mangoes at its end."""
    attach = np.asarray(attach, np.float32)
    end = attach + np.array([rng.uniform(-0.02, 0.02), -drop], np.float32)
    mid = 0.5 * (attach + end) + np.array([rng.uniform(-0.015, 0.015), 0.0])
    stalk = catmull([attach, mid, end], 12)
    sw = max(2.0, 0.006 * cv.res)
    cv.over(WOOD_OUTLINE, stroke(cv.h, cv.w, cv.px(stalk), sw + 2))
    cv.over(BARK_MID, stroke(cv.h, cv.w, cv.px(stalk), sw))
    spread = [0.0] if count == 1 else list(np.linspace(-1, 1, count))
    top = cv.px(end[None])[0]
    for i, k in enumerate(spread):
        ang = 16.0 * k + rng.uniform(-6, 6)
        L = length * rng.uniform(0.92, 1.08) * cv.res
        rotten = rotten_one and i == count - 1
        spr = mango_sprite(rng, L, ang, rotten=rotten)
        rad = math.radians(ang)
        off = 0.6 * L
        cx = top[0] + math.sin(rad) * off + k * 0.28 * L
        cy = top[1] + math.cos(rad) * off
        ped = np.stack([top, [cx - math.sin(rad) * off * 0.85, cy - math.cos(rad) * off * 0.85]])
        cv.over(WOOD_OUTLINE, stroke(cv.h, cv.w, ped, sw + 1))
        cv.paste(spr, cx, cy)
        if rotten:
            for j in range(flies):
                a = rng.uniform(0, 2 * math.pi)
                draw_fly(cv, cv.world((cx + math.cos(a) * L * 0.8, cy + math.sin(a) * L * 0.65)), length * 0.14, rng)


# =========================================================================================== outfit A design
TREE_CENTER_X = -0.0689  # model x the design is centred on (middle of the bind-pose bounding box)
TREE_RES = 580.0  # canvas pixels per metre (the outfit textures hold ~360-500 texels per metre)
TREE_BOUNDS = (-0.80, 0.80, 0.20, 2.35)  # canvas x0, x1, y0, y1 in metres
TREE_SEEDS = {"front": 11, "back": 12}


def _tree_front(cv, rng):
    art = cv.blank_like()
    B = Branch
    trunk = B([(-0.21, 0.46), (-0.20, 0.72), (-0.15, 0.98), (-0.07, 1.22), (-0.01, 1.45), (0.0, 1.62)], 0.105, 0.07, rng)
    roots = [B([(-0.20, 0.64), (-0.31, 0.57), (-0.40, 0.48)], 0.04, 0.012, rng),
             B([(-0.19, 0.62), (-0.09, 0.55), (-0.03, 0.46)], 0.035, 0.012, rng)]
    L1 = B([(-0.02, 1.56), (-0.14, 1.68), (-0.27, 1.79), (-0.38, 1.93), (-0.44, 2.08)], 0.05, 0.018, rng)
    L2 = B([(0.0, 1.58), (0.10, 1.70), (0.22, 1.77), (0.36, 1.82)], 0.045, 0.018, rng)
    L3 = B([(0.0, 1.60), (-0.03, 1.78), (-0.08, 1.95), (-0.12, 2.12)], 0.032, 0.012, rng)
    low = B([(-0.07, 1.21), (0.06, 1.17), (0.20, 1.10), (0.34, 1.02), (0.47, 0.97)], 0.04, 0.014, rng)
    tw1 = B([(-0.24, 1.77), (-0.36, 1.74), (-0.48, 1.66)], 0.014, 0.006, rng)
    tw2 = B([(0.22, 1.07), (0.26, 0.96), (0.33, 0.86)], 0.013, 0.006, rng)
    draw_wood(art, [trunk, *roots, L1, L2, L3, low, tw1, tw2], rng, rot=0.30, rot_bias_y=0.45, rot_bias=0.45)
    draw_bracket(art, (-0.12, 0.92), 0.13, rng, shelves=3, side=1.0)
    draw_bracket(art, (-0.08, 1.32), 0.09, rng, shelves=2, side=-1.0)
    leaves_on(art, L1, rng, 6, start=0.55)
    leaves_on(art, L2, rng, 5, start=0.5)
    leaves_on(art, L3, rng, 5, start=0.45)
    leaves_on(art, low, rng, 6, start=0.45)
    leaves_on(art, tw1, rng, 4, start=0.3)
    leaves_on(art, tw2, rng, 3, start=0.3)
    hang_mangoes(art, L1.at(0.42)[0], rng, count=2, length=0.12, drop=0.05)
    hang_mangoes(art, low.at(0.72)[0], rng, count=2, length=0.12, drop=0.05)
    hang_mangoes(art, L2.at(0.5)[0], rng, count=1, length=0.12, drop=0.05, rotten_one=True, flies=2)
    cv.merge(art)


def _tree_back(cv, rng):
    art = cv.blank_like()
    B = Branch
    trunk = B([(0.21, 0.46), (0.20, 0.74), (0.16, 0.98), (0.11, 1.20), (0.10, 1.38)], 0.10, 0.07, rng)
    roots = [B([(0.20, 0.64), (0.31, 0.57), (0.40, 0.48)], 0.04, 0.012, rng),
             B([(0.19, 0.62), (0.09, 0.55), (0.05, 0.46)], 0.035, 0.012, rng)]
    up = B([(0.10, 1.30), (0.22, 1.42), (0.34, 1.58), (0.45, 1.78)], 0.045, 0.018, rng)
    left = B([(0.10, 1.14), (-0.05, 1.10), (-0.22, 1.02), (-0.42, 0.94)], 0.036, 0.012, rng)
    tw = B([(-0.20, 1.03), (-0.26, 0.92), (-0.34, 0.84)], 0.012, 0.006, rng)
    draw_wood(art, [trunk, *roots, up, left, tw], rng, rot=0.32, rot_bias_y=0.45, rot_bias=0.45)
    draw_bracket(art, (0.16, 0.86), 0.13, rng, shelves=3, side=-1.0)
    leaves_on(art, up, rng, 6, start=0.45)
    leaves_on(art, left, rng, 6, start=0.4)
    leaves_on(art, tw, rng, 3, start=0.3)
    hang_mangoes(art, left.at(0.55)[0], rng, count=2, length=0.12, drop=0.05)
    cv.merge(art)


def draw_outfit_tree(view: str) -> Canvas:
    """The tree for one side of the outfit ("front" or "back"), on a premultiplied canvas in metres."""
    cv = Canvas(*TREE_BOUNDS, TREE_RES)
    (_tree_front if view == "front" else _tree_back)(cv, np.random.default_rng(TREE_SEEDS[view]))
    return cv


def sample_canvas(cv: Canvas, u: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear lookup of premultiplied RGBA at world points; transparent outside the canvas."""
    n = len(u)
    cols = 1024  # cv2.remap wants both sides of its maps under 32767, so the points go in as rows of 1024
    rows = max(1, -(-n // cols))
    px = np.full(rows * cols, -1e4, np.float32)
    py = np.full(rows * cols, -1e4, np.float32)
    px[:n] = (u - cv.x0) * cv.res - 0.5
    py[:n] = (cv.y1 - y) * cv.res - 0.5
    out = cv2.remap(cv.rgba, px.reshape(rows, cols), py.reshape(rows, cols), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return out.reshape(-1, 4)[:n]


def project_tree(pos: np.ndarray, nrm: np.ndarray, front: Canvas, back: Canvas) -> np.ndarray:
    """Premultiplied RGBA of the tree on surface points (glTF bind pose): front art on surfaces that face the
    front, back art on surfaces that face the back, fading out on the sides."""
    u = pos[:, 0] - TREE_CENTER_X
    nz = nrm[:, 2] / (np.linalg.norm(nrm, axis=1) + 1e-9)
    wf = smoothstep(-0.05, 0.35, nz)[:, None]
    wb = smoothstep(-0.05, 0.35, -nz)[:, None]
    return sample_canvas(front, u, pos[:, 1]) * wf + sample_canvas(back, -u, pos[:, 1]) * wb
