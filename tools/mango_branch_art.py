"""Art for Skill 2 (Ice Path) as a "galho carregado": the path is the top of a thick mango branch, with leaf tufts,
falling leaves and mangoes hanging underneath (the model is in mango_hanging.py).

  * branch_tile(): the floor (ice_path_color_png_5abfa2f6, 2048 x 2048, seamless, x across the path, y along it,
    one tile for about 2 m): smooth warm grey-brown bark with fine lengthwise lines, lenticel dashes and two growth
    rings, plus a few small patches of white rot (ragged white mould following the grain, a few specks and a
    little rot creeping along some cracks), kept light on purpose: only a few percent of the bark.
  * normal_roughness(): the matching NormalRoughness map (normal XY in RG, Z in B, roughness in A), from the bark's
    own height, not from its colours; the mould is a little raised and more matte.
  * twig_sheet(): mango_leaf_sheet (2 frames of 512 x 512 side by side): a short twig with alternate long leaves,
    then one whose tip has young copper leaves. Never a fan of leaves from one point.
  * leaf_sheet(): mango_leaf_fall (same layout): one green mango leaf, then one going yellow.

Everything is procedural and painted in its final colours (the particles are tinted white).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

import mango_tree_art as mta

F = np.float32

BARK_STOPS = [(0.0, (104, 82, 64)), (0.45, (140, 114, 88)), (0.75, (168, 140, 108)), (1.0, (186, 160, 126))]
ROT_WHITE = (238, 235, 224)
ROT_FRINGE = (214, 218, 202)  # a touch of grey-green where the mould thins out


def C(*v):
    return np.array(v, F) / 255.0


def ss(e0, e1, x):
    t = np.clip((np.asarray(x, F) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, F)
    return a + (b - a) * t[..., None]


def ramp(t, stops):
    xs = np.array([p for p, _ in stops], F)
    cs = np.array([c for _, c in stops], F) / 255.0
    return np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], -1).astype(F)


# ---- seamless noise -----------------------------------------------------------------------------------------
def pnoise(h, w, cy, cx, rng):
    g = rng.random((max(2, int(cy)), max(2, int(cx)))).astype(F)
    up = cv2.resize(np.tile(g, (3, 3)), (3 * w, 3 * h), interpolation=cv2.INTER_CUBIC)
    return up[h:2 * h, w:2 * w]


def pfbm(h, w, rng, base=(4, 4), octaves=4, gain=0.5):
    out = np.zeros((h, w), F)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * pnoise(h, w, base[0] * 2 ** o, base[1] * 2 ** o, rng)
        tot += amp
        amp *= gain
    return out / tot


def warp(img, dx, dy):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    return cv2.remap(img, (xx + dx).astype(F), (yy + dy).astype(F), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


class WrapPainter:
    """Paint with cv2 on a padded canvas and fold the margins back, so marks that cross the border wrap."""

    def __init__(self, n, pad=None):
        self.n = n
        self.p = pad if pad is not None else n // 4
        self.m = np.zeros((n + 2 * self.p, n + 2 * self.p), F)

    def xy(self, x, y):
        return int(round((x + self.p) * 16)), int(round((y + self.p) * 16))

    def fold(self):
        n, p, m = self.n, self.p, self.m
        out = np.zeros((n, n), F)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                ys, xs = p + oy * n, p + ox * n
                y0, y1 = max(0, ys), min(m.shape[0], ys + n)
                x0, x1 = max(0, xs), min(m.shape[1], xs + n)
                if y1 <= y0 or x1 <= x0:
                    continue
                out[y0 - ys:y1 - ys, x0 - xs:x1 - xs] = np.maximum(out[y0 - ys:y1 - ys, x0 - xs:x1 - xs], m[y0:y1, x0:x1])
        return out


def _wrap_blur(img, sigma):
    p = int(sigma * 4) + 2
    big = np.pad(img, ((p, p), (p, p)), mode="wrap")
    return cv2.GaussianBlur(big, (0, 0), sigma)[p:-p, p:-p]


# ---- the floor ------------------------------------------------------------------------------------------------
def white_rot(N, rng, lines):
    """The white rot, kept light: a few ragged patches of white mould stretched along the grain (mottled, with the
    bark's cracks still showing through, a fibrous margin and a broken dark zone line around them), a little rot
    creeping along some cracks and a few soft specks. Returns (coverage, zone line, halo), each 0..1; the halo is the
    bark around a patch, a little greyer."""
    s = N / 2048.0
    yy, xx = np.mgrid[0:N, 0:N].astype(F)
    wx, wy = pfbm(N, N, rng, (26, 18), 3) - 0.5, pfbm(N, N, rng, (26, 18), 3) - 0.5  # makes the outlines ragged
    env = np.zeros((N, N), F)
    for _ in range(int(rng.integers(3, 5))):
        cx, cy = rng.random() * N, rng.random() * N
        rx = rng.uniform(52, 88) * s
        ry = rx * rng.uniform(1.6, 2.4)  # rot follows the grain
        dx = ((xx - cx + N / 2) % N) - N / 2 + wx * rx * 1.5
        dy = ((yy - cy + N / 2) % N) - N / 2 + wy * ry * 1.2
        env = np.maximum(env, np.exp(-((dx / rx) ** 2 + (dy / ry) ** 2)))
    mid = pfbm(N, N, rng, (64, 44), 3)
    fine = pfbm(N, N, rng, (150, 110), 2)
    fibres = pfbm(N, N, rng, (10, 160), 3)  # long thin threads along the grain
    broken = pfbm(N, N, rng, (40, 28), 2)
    shape = env * (0.70 + 0.75 * (mid - 0.5))
    core = ss(0.36, 0.50, shape)
    margin = ss(0.16, 0.36, shape) * ss(0.50, 0.66, fibres) * (1 - core)
    cover = core * (0.60 + 0.34 * fine) * (1 - 0.40 * lines) + margin * 0.45
    zone = np.exp(-((shape - 0.27) / 0.012) ** 2) * ss(0.48, 0.66, broken) * ss(0.05, 0.2, env)
    creep = lines * ss(0.70, 0.82, pfbm(N, N, rng, (5, 4), 3)) * ss(0.45, 0.7, fibres) * 0.55  # rot in some cracks
    specks = WrapPainter(N, 64)
    for _ in range(int(rng.integers(16, 24))):
        x, y = rng.random() * N, rng.random() * N
        r = rng.uniform(2.0, 5.5) * s
        cv2.ellipse(specks.m, specks.xy(x, y), (int(r * 16), int(r * rng.uniform(1.0, 1.7) * 16)), 0, 0, 360,
                    rng.uniform(0.35, 0.6), -1, cv2.LINE_AA, shift=4)
    sp = _wrap_blur(specks.fold(), 1.1 * s) * (0.7 + 0.3 * fine)
    cover = np.clip(np.maximum(np.maximum(cover, creep), sp), 0, 1)
    halo = np.clip(ss(0.06, 0.32, env) - core, 0, 1) * 0.8
    return cover.astype(F), zone.astype(F), halo.astype(F)


def branch_tile(N=2048, seed=41, rot=True):
    """Returns (colour (N, N, 3) 0..1, height (N, N), rot coverage (N, N))."""
    rng = np.random.default_rng(seed)
    s = N / 1024.0
    yy, xx = np.mgrid[0:N, 0:N].astype(F)
    u = (xx + 0.5) / N
    wx = (pfbm(N, N, rng, (2, 4), 3) - 0.5) * N * 0.035
    fiss = warp(pfbm(N, N, rng, (3, 30), 4), wx, wx * 0)
    plates = warp(pfbm(N, N, rng, (5, 12), 3), wx, wx * 0)
    ridge = 1 - np.abs(2 * fiss - 1)
    lines = ss(0.80, 0.96, ridge)
    col = ramp(np.clip(0.35 + 0.8 * (plates - 0.5) + 0.15 * (fiss - 0.5), 0, 1), BARK_STOPS)
    col = mix(col, C(70, 52, 40), lines * 0.75)
    # lenticel dashes across the branch
    wp = WrapPainter(N, 32)
    for _ in range(int(140 * s * s)):
        x, y = rng.random() * N, rng.random() * N
        L = rng.uniform(3, 7) * s
        cv2.ellipse(wp.m, wp.xy(x, y), (int(L * 16), int(1.2 * 16 * s)), 0, 0, 360, 1.0, -1, cv2.LINE_AA, shift=4)
    dash = _wrap_blur(wp.fold(), 0.8 * s)
    col = mix(col, C(188, 168, 134), dash * 0.45)
    # two growth rings (nodes) per tile, where old leaves were
    for vy in (0.27, 0.77):
        band = np.exp(-((yy / N - vy) / 0.006) ** 2) * (0.6 + 0.4 * pnoise(N, N, 2, 16, rng))
        col = mix(col, C(92, 70, 54), band * 0.55)
    # a rounded branch: a little lighter on the crown. Kept gentle, because the path's UV may repeat the tile across
    shade = 0.88 + 0.14 * np.clip(np.cos((u - 0.45) * math.pi * 0.92), 0, 1) ** 0.8
    col = col * shade[..., None]
    hgt = 0.5 * plates - 0.7 * lines + 0.3 * dash
    cover = np.zeros((N, N), F)
    if rot:
        cover, zone, halo = white_rot(N, rng, lines)
        col = mix(col, C(178, 170, 152), halo * 0.30)  # the wood around the rot is bleached
        col = mix(col, C(52, 38, 28), zone * 0.35)  # and edged by a broken dark zone line here and there
        tone = pfbm(N, N, rng, (40, 30), 2)
        white = mix(np.broadcast_to(C(*ROT_FRINGE), col.shape), np.broadcast_to(C(*ROT_WHITE), col.shape),
                    ss(0.25, 0.75, cover))
        white = white * (0.94 + 0.10 * tone[..., None])
        col = mix(col, white, cover)
        hgt = hgt + 0.35 * cover * (0.6 + 0.4 * tone)
    return np.clip(col, 0, 1).astype(F), hgt.astype(F), cover


def normal_roughness(hgt, cover=None, strength=5.0, rough=0.70, rot_rough=0.92):
    """Source 2 NormalRoughness map (uint8 RGBA: normal XY in RG, Z in B, roughness in A) from a height map."""
    N = hgt.shape[0]
    st = strength * (N / 1024.0)
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5 * st
    gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5 * st
    n = np.dstack([-gx, -gy, np.ones_like(hgt)]).astype(F)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    r = np.full(hgt.shape, rough, F)
    if cover is not None:
        r = r + (rot_rough - rough) * cover
    out = np.dstack([n * 0.5 + 0.5, r[..., None]])
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---- sprites --------------------------------------------------------------------------------------------------
def _straight(spr):
    a = spr[..., 3:4]
    rgb = np.where(a > 1e-4, spr[..., :3] / np.maximum(a, 1e-4), 0)
    return np.concatenate([np.clip(rgb, 0, 1), a], -1).astype(F)


def _crop(spr, pad=4):
    ys, xs = np.nonzero(spr[..., 3] > 0.01)
    if not len(ys):
        return spr
    return spr[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]


def _bleed(spr, passes=6):
    """Spread the edge colours into the transparent pixels, so filtering never pulls in black."""
    rgb, a = spr[..., :3].copy(), spr[..., 3]
    w = (a > 0.02).astype(F)
    acc, wt = rgb * w[..., None], w.copy()
    for k in range(passes):
        sig = 2.0 * (k + 1)
        acc = cv2.GaussianBlur(rgb * w[..., None], (0, 0), sig)
        wt = cv2.GaussianBlur(w, (0, 0), sig)
        fill = acc / np.maximum(wt[..., None], 1e-5)
        rgb = np.where(w[..., None] > 0, rgb, np.where(wt[..., None] > 1e-4, fill, rgb))
        w = np.maximum(w, (wt > 1e-4).astype(F))
    return np.dstack([rgb, a]).astype(F)


def _frame(spr, size=512, fill=0.94):
    """Fit a sprite in a size x size frame, centred, its longest side at `fill` of the frame."""
    h, w = spr.shape[:2]
    k = size * fill / max(h, w)
    sm = cv2.resize(spr, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 4), F)
    y0, x0 = (size - sm.shape[0]) // 2, (size - sm.shape[1]) // 2
    out[y0:y0 + sm.shape[0], x0:x0 + sm.shape[1]] = sm
    return out


def twig_sprite(seed, young=False, n_leaves=4, res=640):
    """A short mango twig with alternate long leaves and one at the tip (straight RGBA, 0..1)."""
    rng = np.random.default_rng(seed)
    cv = mta.Canvas(-0.5, 0.5, -0.5, 0.5, res)
    a0 = rng.uniform(-0.3, 0.3)
    p0 = np.array([-0.38, -0.30], F)
    d = np.array([math.cos(0.75 + a0), math.sin(0.75 + a0)], F)
    L = 0.62
    pts = np.stack([p0 + d * L * t + np.array([0, -0.03 * math.sin(math.pi * t)]) for t in np.linspace(0, 1, 12)])
    cv.over(C(70, 48, 30), mta.stroke(cv.h, cv.w, cv.px(pts), max(2.0, 0.012 * res)))
    for i, t in enumerate(np.linspace(0.25, 0.85, n_leaves - 1)):
        p = p0 + d * L * t
        side = 1 if i % 2 == 0 else -1
        ang = math.radians(rng.uniform(38, 55)) * side
        c, s = math.cos(ang), math.sin(ang)
        ld = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c], F)
        kind = "young" if (young and i >= n_leaves - 2) else "green"  # young copper leaves only near the tip
        mta.draw_leaf(cv, p, ld, rng.uniform(0.28, 0.36), rng, kind=kind)
    mta.draw_leaf(cv, p0 + d * L, d, rng.uniform(0.30, 0.36), rng, kind="young" if young else "green")
    return _crop(_straight(cv.rgba))


def leaf_sprite(seed, kind="green", res=512):
    rng = np.random.default_rng(seed)
    cv = mta.Canvas(-0.5, 0.5, -0.5, 0.5, res)
    ang = math.radians(rng.uniform(35, 55))  # diagonal, so it fills the square frame
    d = np.array([math.cos(ang), math.sin(ang)], F)
    mta.draw_leaf(cv, -d * 0.40, d, 0.80, rng, kind=kind)
    return _crop(_straight(cv.rgba))


def _sheet(left, right):
    sheet = np.hstack([_frame(left), _frame(right)])
    sheet = _bleed(sheet)
    return np.clip(sheet * 255.0 + 0.5, 0, 255).astype(np.uint8)


def twig_sheet() -> np.ndarray:
    """mango_leaf_sheet: frame 0 a green twig, frame 1 one with young copper leaves at its tip (1024 x 512 RGBA uint8)."""
    return _sheet(twig_sprite(300), twig_sprite(302, young=True))


def leaf_sheet() -> np.ndarray:
    """mango_leaf_fall: frame 0 a green leaf, frame 1 a leaf going yellow (1024 x 512 RGBA uint8)."""
    return _sheet(leaf_sprite(400, "green"), leaf_sprite(413, "sick"))


if __name__ == "__main__":
    import os
    import sys
    import time
    from PIL import Image

    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    col, hgt, cover = branch_tile()
    print(f"tile {time.time() - t0:.1f}s, white rot covers {cover.mean() * 100:.1f}% (patches > 0.5: "
          f"{(cover > 0.5).mean() * 100:.1f}%)")
    Image.fromarray((col * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, "skill2_branch_color.png"))
    Image.fromarray(normal_roughness(hgt, cover)).save(os.path.join(out, "skill2_branch_normal.png"))
    Image.fromarray(twig_sheet(), "RGBA").save(os.path.join(out, "skill2_mango_leaf_sheet.png"))
    Image.fromarray(leaf_sheet(), "RGBA").save(os.path.join(out, "skill2_mango_leaf_fall.png"))
    print("done", f"{time.time() - t0:.1f}s")
